use crate::{
    config::{Config, InputKind},
    media::{Frame, Source},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const RETRY_DELAY: Duration = Duration::from_secs(5);

/// main 與 preview 共用輸入恢復流程；模型與 TCP 連線不隨輸入重建。
pub struct RetryingSource {
    config: Config,
    source: Option<Source>,
    running: Arc<AtomicBool>,
    next_index: u64,
    has_frames: bool,
    generation: u64,
}

impl RetryingSource {
    pub fn open(config: &Config, running: Arc<AtomicBool>) -> Self {
        let mut source = Self {
            config: config.clone(),
            source: None,
            running,
            next_index: 0,
            has_frames: false,
            generation: 0,
        };
        source.reopen();
        source
    }

    fn reopen(&mut self) -> bool {
        while self.running.load(Ordering::Relaxed) {
            match Source::open(&self.config) {
                Ok(source) => {
                    self.source = Some(source);
                    self.has_frames = false;
                    self.generation += 1;
                    return true;
                }
                Err(error) => {
                    if !self.retry(&format!("影像來源開啟失敗：{error:#}")) {
                        return false;
                    }
                }
            }
        }
        false
    }

    fn retry(&mut self, reason: &str) -> bool {
        // 先釋放攝影機或解碼程序，再等待；避免重開時裝置仍被占用。
        self.source = None;
        if !self.running.load(Ordering::Relaxed) {
            return false;
        }
        tracing::warn!(
            retry_seconds = RETRY_DELAY.as_secs(),
            "{reason}；5 秒後重試影像來源"
        );
        wait(RETRY_DELAY, &self.running)
    }

    pub fn next_frame(&mut self) -> Option<Frame> {
        while self.running.load(Ordering::Relaxed) {
            let Some(source) = &mut self.source else {
                return None;
            };
            let reason = match source.next_frame() {
                Ok(Some(mut frame)) => {
                    if !self.has_frames {
                        tracing::info!("影像來源已就緒，開始讀取影格");
                    }
                    self.has_frames = true;
                    // 重新連線後解碼器會從零編號，對外幀號維持遞增。
                    frame.index = self.next_index;
                    self.next_index += 1;
                    return Some(frame);
                }
                Ok(None)
                    if self.has_frames
                        && !matches!(
                            self.config.input.kind,
                            InputKind::Camera | InputKind::Stream
                        ) =>
                {
                    return None;
                }
                Ok(None) => "影像來源中斷或沒有可讀取的影格".into(),
                Err(error) => format!("影像來源讀取失敗：{error:#}"),
            };
            if !self.retry(&reason) || !self.reopen() {
                break;
            }
        }
        None
    }

    pub fn fps(&self) -> Option<f64> {
        self.source.as_ref().and_then(Source::fps)
    }
    pub fn original_fps(&self) -> Option<f64> {
        self.source.as_ref().and_then(Source::original_fps)
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

fn wait(duration: Duration, running: &AtomicBool) -> bool {
    let started = Instant::now();
    while running.load(Ordering::Relaxed) {
        let Some(remaining) = duration.checked_sub(started.elapsed()) else {
            return true;
        };
        std::thread::sleep(remaining.min(Duration::from_millis(50)));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_wait_is_five_seconds_and_can_be_cancelled() {
        assert_eq!(RETRY_DELAY, Duration::from_secs(5));
        let running = Arc::new(AtomicBool::new(true));
        let flag = running.clone();
        let started = Instant::now();
        let thread = std::thread::spawn(move || wait(RETRY_DELAY, &flag));
        std::thread::sleep(Duration::from_millis(20));
        running.store(false, Ordering::Relaxed);
        assert!(!thread.join().unwrap());
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}
