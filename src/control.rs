use std::{
    io::{self, BufRead},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
};

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    TogglePreview,
    PreviewOn,
    PreviewOff,
    Stop,
}

pub fn parse(line: &str) -> Option<Command> {
    match line.trim().to_ascii_lowercase().as_str() {
        "v" => Some(Command::TogglePreview),
        "preview on" => Some(Command::PreviewOn),
        "preview off" => Some(Command::PreviewOff),
        "q" => Some(Command::Stop),
        _ => None,
    }
}

pub fn listen(enabled: bool, running: Arc<AtomicBool>) -> Receiver<Command> {
    let (sender, receiver) = mpsc::channel();
    if enabled {
        eprintln!("控制：v + Enter 切換預覽；preview on/off + Enter 指定狀態；q + Enter 結束。");
        thread::spawn(move || {
            for line in io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                if let Some(command) = parse(&line) {
                    let stop = command == Command::Stop;
                    if stop {
                        running.store(false, Ordering::Relaxed);
                    }
                    if sender.send(command).is_err() || stop {
                        break;
                    }
                }
            }
        });
    }
    receiver
}
