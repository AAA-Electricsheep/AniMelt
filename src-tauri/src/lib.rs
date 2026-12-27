use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent, State};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct BackendState {
    port: u16,
    child: Mutex<Option<Child>>,
}

fn find_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(18765)
}

fn find_project_root() -> PathBuf {
    // 1. Walk up from current executable (works for both target/release/*.exe and installed portable dir)
    if let Ok(exe) = std::env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        for _ in 0..6 {
            if let Some(dir) = cur {
                if dir.join("backend").join("main.py").exists() {
                    return dir.to_path_buf();
                }
                cur = dir.parent();
            }
        }
    }
    // 2. Walk up from current working directory
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        for _ in 0..4 {
            if let Some(dir) = cur {
                if dir.join("backend").join("main.py").exists() {
                    return dir.to_path_buf();
                }
                cur = dir.parent();
            }
        }
    }
    // 3. Fallback to current working directory
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn find_python_exe(project_root: &Path) -> PathBuf {
    let mut candidates = vec![
        project_root.join("python").join("python.exe"),
        project_root.join(".venv").join("Scripts").join("python.exe"),
    ];
    if let Ok(py_env) = std::env::var("ANIMELT_PYTHON") {
        candidates.insert(0, PathBuf::from(py_env));
    }
    if let Ok(prefix) = std::env::var("CONDA_PREFIX") {
        candidates.push(PathBuf::from(prefix).join("python.exe"));
    }
    for p in candidates {
        if p.exists() {
            return p;
        }
    }
    // Discover Conda environment `animelt` dynamically via `conda info --base`
    let mut conda_cmd = Command::new("conda");
    conda_cmd
        .args(["info", "--base"])
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    conda_cmd.creation_flags(CREATE_NO_WINDOW);
    if let Ok(out) = conda_cmd.output() {
        if out.status.success() {
            let base = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !base.is_empty() {
                for env_name in ["animelt", "2d3d-milet"] {
                    let p = PathBuf::from(&base)
                        .join("envs")
                        .join(env_name)
                        .join("python.exe");
                    if p.exists() {
                        return p;
                    }
                }
            }
        }
    }
    PathBuf::from("python")
}

fn spawn_backend(port: u16) -> Option<Child> {
    let root = find_project_root();
    let py = find_python_exe(&root);

    let mut cmd = Command::new(&py);
    cmd.current_dir(&root)
        .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        .env("PYTHONUTF8", "1")
        .args([
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd.spawn().ok()
}

#[tauri::command]
async fn get_backend_url(state: State<'_, BackendState>) -> Result<String, String> {
    let port = state.port;
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Ok(format!("http://127.0.0.1:{}", port));
        }
        std::thread::sleep(Duration::from_millis(120));
    }
    Ok(format!("http://127.0.0.1:{}", port))
}

fn kill_backend(app_handle: &tauri::AppHandle) {
    if let Some(state) = app_handle.try_state::<BackendState>() {
        if let Ok(mut guard) = state.child.lock() {
            if let Some(mut c) = guard.take() {
                #[cfg(target_os = "windows")]
                {
                    let pid = c.id().to_string();
                    let _ = Command::new("taskkill")
                        .args(["/PID", &pid, "/T", "/F"])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .creation_flags(CREATE_NO_WINDOW)
                        .status();
                }
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port = find_free_port();
    let child = spawn_backend(port);

    let app = tauri::Builder::default()
        .manage(BackendState {
            port,
            child: Mutex::new(child),
        })
        .invoke_handler(tauri::generate_handler![get_backend_url])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                kill_backend(window.app_handle());
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building AniMelt desktop app");

    app.run(|app_handle, event| match event {
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            kill_backend(app_handle);
            if matches!(event, RunEvent::Exit) {
                std::process::exit(0);
            }
        }
        _ => {}
    });
}
