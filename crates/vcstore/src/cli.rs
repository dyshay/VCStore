//! The command line.

use std::path::PathBuf;

pub const USAGE: &str = "\
usage:
  vcstore run [options] <the title's executable, or its folder> [-- <title arguments>]
  vcstore --version

options of run:
  --series-s        the title runs as on Xbox Series S (default: Series X)
  --strict          no Windows API passes through to the host: only our HLE
  --unimplemented zero|trap
                    an import nobody provides returns 0 (default) or stops the run
  --no-gpu          no device, no window, no back end: the loader, the HLE and mem only
  --warp            the WARP software device instead of the card
  --debug-layer     the Direct3D 12 debug layer
  --size <W>x<H>    the window's size (default 1920x1080)
  --mem-oracle      mem copies every range a submission reads, every time (always
                    copy, the reference the classes are checked against): a diagnostic

Each run logs to %LOCALAPPDATA%\\vcstore\\runs\\<date-time> (VCSTORE_HOME\\runs if set).
";

/// What an import nobody provides does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unimplemented {
    Zero,
    Trap,
}

/// `vcstore run`'s settings.
// One flag per command-line option.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub exe: PathBuf,
    pub title_args: Vec<String>,
    pub series_s: bool,
    pub strict: bool,
    pub unimplemented: Unimplemented,
    pub gpu: bool,
    pub warp: bool,
    pub debug_layer: bool,
    pub size: (u32, u32),
    /// `mem` is "always copy" instead of the classes.
    pub mem_oracle: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Version,
    Help,
    Run(Run),
}

fn size(text: &str) -> Result<(u32, u32), String> {
    let (w, h) = text.split_once(['x', 'X']).ok_or_else(|| format!("--size {text}: <W>x<H>"))?;
    let n = |t: &str| t.trim().parse::<u32>().ok().filter(|&v| (64..=16384).contains(&v));
    match (n(w), n(h)) {
        (Some(w), Some(h)) => Ok((w, h)),
        _ => Err(format!("--size {text}: two numbers from 64 to 16384")),
    }
}

/// Reads the arguments (the program's name left out).
pub fn parse(args: &[String]) -> Result<Command, String> {
    let Some((first, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match first.as_str() {
        "--version" | "-V" | "version" => return Ok(Command::Version),
        "--help" | "-h" | "help" => return Ok(Command::Help),
        "run" => {}
        other => return Err(format!("unknown command {other:?}")),
    }
    let mut run = Run {
        exe: PathBuf::new(),
        title_args: Vec::new(),
        series_s: false,
        strict: false,
        unimplemented: Unimplemented::Zero,
        gpu: true,
        warp: false,
        debug_layer: false,
        size: (1920, 1080),
        mem_oracle: false,
    };
    let mut exe = None;
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--" => {
                run.title_args = it.by_ref().cloned().collect();
            }
            "--series-s" => run.series_s = true,
            "--strict" => run.strict = true,
            "--no-gpu" => run.gpu = false,
            "--warp" => run.warp = true,
            "--debug-layer" => run.debug_layer = true,
            "--mem-oracle" => run.mem_oracle = true,
            "--unimplemented" => {
                run.unimplemented = match it.next().map(String::as_str) {
                    Some("zero") => Unimplemented::Zero,
                    Some("trap") => Unimplemented::Trap,
                    other => return Err(format!("--unimplemented {other:?}: zero or trap")),
                };
            }
            "--size" => {
                run.size = size(it.next().ok_or("--size needs <W>x<H>")?)?;
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            path if exe.is_none() => exe = Some(PathBuf::from(path)),
            extra => return Err(format!("one executable only ({extra:?} is a second)")),
        }
    }
    run.exe = exe.ok_or("run needs the title's executable, or its folder")?;
    Ok(Command::Run(run))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn commands_and_options() {
        assert_eq!(parse(&[]), Ok(Command::Help));
        assert_eq!(parse(&args(&["--version"])), Ok(Command::Version));
        let Ok(Command::Run(r)) = parse(&args(&[
            "run", "--series-s", "--no-gpu", "--unimplemented", "trap", "--size", "1280x720",
            r"D:\t\Game.exe", "--", "-a", "--b",
        ])) else {
            panic!("a run");
        };
        assert_eq!(r.exe, PathBuf::from(r"D:\t\Game.exe"));
        assert!(r.series_s && !r.gpu && !r.strict && !r.warp && !r.mem_oracle);
        assert_eq!(r.unimplemented, Unimplemented::Trap);
        assert_eq!(r.size, (1280, 720));
        assert_eq!(r.title_args, ["-a", "--b"]);
        let Ok(Command::Run(r)) = parse(&args(&["run", "--mem-oracle", "a"])) else {
            panic!("a run");
        };
        assert!(r.mem_oracle);
        assert!(parse(&args(&["run"])).is_err());
        assert!(parse(&args(&["run", "a", "b"])).is_err());
        assert!(parse(&args(&["run", "--size", "10x10", "a"])).is_err());
        assert!(parse(&args(&["run", "--fast", "a"])).is_err());
        assert!(parse(&args(&["play"])).is_err());
    }
}
