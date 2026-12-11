use crate::{main_config::TcpConfig, result::Detection};
use anyhow::Result;
use chrono::{DateTime, FixedOffset, SecondsFormat, Utc};
use serde::Serialize;
use std::{
    io::Write,
    net::{SocketAddr, TcpStream, ToSocketAddrs},
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, SystemTime},
};

#[derive(Debug, Serialize)]
pub struct Message {
    pub frame_id: u64,
    pub time: String,
    pub detections: Vec<BoxResult>,
}

#[derive(Debug, Serialize)]
pub struct BoxResult {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub conf: f32,
}

impl Message {
    pub fn new(frame_id: u64, read_time: SystemTime, detections: &[Detection]) -> Self {
        let time: DateTime<Utc> = read_time.into();
        Self {
            frame_id,
            time: time
                .with_timezone(&FixedOffset::east_opt(8 * 3600).unwrap())
                .to_rfc3339_opts(SecondsFormat::Millis, false),
            detections: detections
                .iter()
                .map(|d| {
                    let [left, top, right, bottom] = d.bbox;
                    BoxResult {
                        x: (left + right) / 2.0,
                        y: (top + bottom) / 2.0,
                        w: right - left,
                        h: bottom - top,
                        conf: d.confidence,
                    }
                })
                .collect(),
        }
    }
    pub fn json_line(&self) -> Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(self)?;
        bytes.push(b'\n');
        Ok(bytes)
    }
}

#[derive(Default)]
struct Pending {
    latest: Option<Vec<u8>>,
    stopped: bool,
    overwritten: u64,
}

pub struct Sender {
    shared: Arc<(Mutex<Pending>, Condvar)>,
    worker: Option<JoinHandle<u64>>,
}

impl Sender {
    pub fn start(config: &TcpConfig) -> Result<Self> {
        // DNS 僅在初始化解析；網路連線及寫入均在背景執行，避免阻塞辨識。
        let addresses: Vec<SocketAddr> = (config.host.as_str(), config.port)
            .to_socket_addrs()?
            .collect();
        anyhow::ensure!(!addresses.is_empty(), "TCP 目標解析不到 IP");
        let shared = Arc::new((Mutex::new(Pending::default()), Condvar::new()));
        let state = shared.clone();
        let worker = thread::spawn(move || transmit(addresses, state));
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }
    pub fn publish(&self, message: &Message) -> Result<()> {
        let bytes = message.json_line()?;
        let (lock, wake) = &*self.shared;
        let mut pending = lock.lock().unwrap();
        if pending.latest.replace(bytes).is_some() {
            pending.overwritten += 1;
        }
        wake.notify_one();
        Ok(())
    }
    pub fn finish(mut self) {
        self.stop();
    }
    fn stop(&mut self) {
        let (lock, wake) = &*self.shared;
        {
            let mut pending = lock.lock().unwrap();
            pending.stopped = true;
            wake.notify_one();
        }
        if let Some(worker) = self.worker.take() {
            let sent = worker.join().unwrap_or(0);
            let overwritten = lock.lock().unwrap().overwritten;
            tracing::info!(
                sent,
                overwritten,
                "TCP 傳輸結束；不提供接收端確認或補送保證"
            );
        }
    }
}
impl Drop for Sender {
    fn drop(&mut self) {
        self.stop();
    }
}

fn transmit(addresses: Vec<SocketAddr>, shared: Arc<(Mutex<Pending>, Condvar)>) -> u64 {
    let (lock, wake) = &*shared;
    let mut socket: Option<TcpStream> = None;
    let mut sent = 0;
    let mut attempt = 0;
    loop {
        let mut pending = lock.lock().unwrap();
        while pending.latest.is_none() && !pending.stopped {
            pending = wake.wait(pending).unwrap();
        }
        if pending.latest.is_none() {
            break;
        }
        let stopped = pending.stopped;
        drop(pending);
        if socket.is_none() {
            // 每輪只嘗試一個位址，限制結束時等待連線的時間。
            let address = addresses[attempt % addresses.len()];
            attempt += 1;
            match TcpStream::connect_timeout(&address, Duration::from_millis(500)) {
                Ok(stream) => {
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    tracing::info!(%address, "TCP 已連線");
                    socket = Some(stream);
                }
                Err(error) => {
                    tracing::warn!(%address, %error, "TCP 無法連線；保留最新結果，稍後重試");
                    if stopped {
                        break;
                    }
                    let pending = lock.lock().unwrap();
                    let (pending, _) = wake
                        .wait_timeout_while(pending, Duration::from_secs(1), |p| !p.stopped)
                        .unwrap();
                    if pending.stopped {
                        break;
                    }
                    continue;
                }
            }
        }
        // 連線完成後才取最新一幀，避免傳送等待連線前的舊結果。
        let bytes = lock.lock().unwrap().latest.take();
        if let Some(bytes) = bytes {
            if let Err(error) = socket.as_mut().unwrap().write_all(&bytes) {
                // 寫入可能只完成部分資料：關閉連線，避免下一筆 JSON 接在半筆資料後面。
                tracing::warn!(%error, "TCP 連線中斷；此幀捨棄，重新連線");
                socket = None;
            } else {
                sent += 1;
            }
        }
    }
    sent
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader},
        net::TcpListener,
        time::UNIX_EPOCH,
    };

    #[test]
    fn protocol_has_center_coordinates_and_offset_timestamp() {
        let detection = Detection {
            class_id: 0,
            class_name: "boat".into(),
            confidence: 0.81,
            bbox: [900.0, 516.0, 1020.0, 564.0],
            mask: None,
        };
        let message = Message::new(123, UNIX_EPOCH, &[detection]);
        let bytes = message.json_line().unwrap();
        assert_eq!(bytes.iter().filter(|&&b| b == b'\n').count(), 1);
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["time"], "1970-01-01T08:00:00.000+08:00");
        assert_eq!(value["detections"][0]["x"], 960.0);
        assert_eq!(value["detections"][0]["y"], 540.0);
        assert_eq!(value["detections"][0]["w"], 120.0);
        assert_eq!(value["detections"][0]["h"], 48.0);
        assert_eq!(value.as_object().unwrap().len(), 3);
        assert_eq!(value["detections"][0].as_object().unwrap().len(), 5);
        assert_eq!(
            serde_json::to_value(Message::new(0, UNIX_EPOCH, &[])).unwrap()["detections"],
            serde_json::json!([])
        );
    }

    #[test]
    fn persistent_connection_transmits_json_lines() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let sender = Sender::start(&TcpConfig {
            host: "127.0.0.1".into(),
            port: listener.local_addr().unwrap().port(),
        })
        .unwrap();
        sender.publish(&Message::new(0, UNIX_EPOCH, &[])).unwrap();
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut reader = BufReader::new(stream);
        for index in 0..30 {
            if index > 0 {
                sender
                    .publish(&Message::new(index, UNIX_EPOCH, &[]))
                    .unwrap();
            }
            let mut line = String::new();
            assert!(reader.read_line(&mut line).unwrap() > 0);
            let result: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert_eq!(result["frame_id"], index);
        }
        sender.finish();
    }

    #[test]
    fn disconnected_receiver_does_not_block_publish_or_shutdown() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let sender = Sender::start(&TcpConfig {
            host: "127.0.0.1".into(),
            port,
        })
        .unwrap();
        let started = std::time::Instant::now();
        for index in 0..100 {
            sender
                .publish(&Message::new(index, UNIX_EPOCH, &[]))
                .unwrap();
        }
        assert!(started.elapsed() < Duration::from_secs(1));
        sender.finish();
        assert!(started.elapsed() < Duration::from_secs(3));
    }
}
