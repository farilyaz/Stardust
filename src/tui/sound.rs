//! Wooden taps, made here and played by whatever player the system has.
use std::process::{Command, Stdio};

pub struct Sound {
    pub on: bool,
    files: Option<[std::path::PathBuf; 2]>,
    last: f64,
}

fn tap(pitch: f32, loud: f32) -> Vec<u8> {
    const RATE: u32 = 44100;
    let mut rng = crate::types::Rng(9);
    let data: Vec<u8> = (0..RATE / 9)
        .flat_map(|i| {
            let t = i as f32 / RATE as f32;
            let tone =
                |f: f32, fade: f32| (std::f32::consts::TAU * f * t).sin() * (-t * fade).exp();
            let click = (rng.unit() * 2.0 - 1.0) * (-t * 420.0).exp() * 0.5;
            let v = (tone(pitch, 70.0) + 0.5 * tone(pitch * 2.7, 120.0) + click) * loud;
            ((v.clamp(-1.0, 1.0) * 32000.0) as i16).to_le_bytes()
        })
        .collect();
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + data.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(RATE.to_le_bytes());
    wav.extend((RATE * 2).to_le_bytes());
    wav.extend(b"\x02\0\x10\0data");
    wav.extend((data.len() as u32).to_le_bytes());
    wav.extend(data);
    wav
}

impl Sound {
    pub fn new() -> Self {
        Sound { on: false, files: None, last: 0.0 }
    }

    pub fn switch(&mut self) {
        self.on = !self.on;
        if self.files.is_none() {
            let dir = std::env::temp_dir();
            let files = ["move", "take"].map(|n| dir.join(format!("stardust-{n}.wav")));
            let made = files
                .iter()
                .zip([tap(235.0, 0.35), tap(165.0, 0.5)])
                .all(|(f, wav)| std::fs::write(f, wav).is_ok());
            self.files = made.then_some(files);
        }
    }

    pub fn play(&mut self, takes: bool, now: f64) {
        let Some(files) = self.files.as_ref().filter(|_| self.on && now - self.last > 0.07) else {
            return;
        };
        self.last = now;
        let player = if cfg!(target_os = "macos") { "afplay" } else { "aplay" };
        let quiet = Stdio::null;
        let started = Command::new(player)
            .arg(&files[takes as usize])
            .stdin(quiet())
            .stdout(quiet())
            .stderr(quiet())
            .spawn();
        if let Ok(mut child) = started {
            std::thread::spawn(move || child.wait());
        }
    }
}
