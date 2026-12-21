"""Portable HF setup, hook configuration, evidence inspection, and offline guide."""
import sys
if sys.version_info < (3, 10):
    sys.stderr.write("HF workflow requires Python 3.10 or newer. Setup is running with "
                     + sys.executable + " (" + sys.version.split()[0] + ").\n"
                     "Run setup with a supported environment's Python executable.\n")
    raise SystemExit(2)
import argparse
import json
from pathlib import Path
import webbrowser
sys.dont_write_bytecode = True
from workflow import runtime, project
ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Check the environment, create task entries, and install verified hook commands")
    setup.add_argument("--project", required=True, type=Path)
    setup.add_argument("--skill", choices=runtime.SKILLS, required=True)
    setup.add_argument("--harness", choices=("codex", "claude"), required=True)
    setup.add_argument("--python", help="Python environment for setup checks and hooks; defaults to this interpreter")
    init = commands.add_parser("init", help="Create task-local smoke, run, postprocess, and hook entries")
    init.add_argument("--project", required=True, type=Path)
    init.add_argument("--skill", choices=runtime.SKILLS, required=True)
    install = commands.add_parser("hooks", help="Preview or merge portable native hook settings")
    install.add_argument("--project", required=True, type=Path)
    install.add_argument("--harness", choices=("codex", "claude"), required=True)
    install.add_argument("--python", help="Hook Python executable; defaults to the interpreter running this setup")
    install.add_argument("--write", action="store_true")
    doctor = commands.add_parser("doctor", help="Check Python and the selected skill's numerical environment")
    doctor.add_argument("--skill", choices=runtime.SKILLS, required=True)
    doctor.add_argument("--python", help="Python executable to check; defaults to the interpreter running setup")
    status = commands.add_parser("status", help="Recheck source and saved-artifact content hashes")
    status.add_argument("--task", required=True, type=Path)
    hook = commands.add_parser("hook", help="Manual hook feedback; reads host event JSON from stdin")
    hook.add_argument("--task", required=True, type=Path)
    commands.add_parser("render", help="Build the offline HTML guide")
    commands.add_parser("guide", help="Open the offline HTML guide")
    args = parser.parse_args()
    try:
        if args.command == "setup":
            task_path = args.project / "hf_task.json"
            if task_path.exists() and runtime.read(task_path).get("skill") != args.skill:
                raise ValueError("Existing task uses another skill; select its skill or use a new calculation folder")
            environment = project.environment_report(args.skill, python=args.python)
            if environment["status"] != "ready":
                print(json.dumps(environment, ensure_ascii=True, allow_nan=False))
                return 2
            project.scaffold(args.project, ROOT, args.skill)
            installed = project.hook_config(args.project, args.harness, write=True, python=environment["python"])
            runtime.write(args.project / ".hf" / "setup_environment.json", environment)
            result = {"status": "installed", "environment": environment, "hooks": installed,
                      "message": "Environment and hook launcher checks passed. Complete the scientific adapter and task configuration, review hooks in the host, and verify native callback delivery."}
        elif args.command == "init":
            result = project.scaffold(args.project, ROOT, args.skill)
        elif args.command == "hooks":
            result = project.hook_config(args.project, args.harness, args.write, python=args.python)
        elif args.command == "doctor":
            result = project.environment_report(args.skill, python=args.python)
            print(json.dumps(result, ensure_ascii=True, allow_nan=False))
            return 0 if result["status"] == "ready" else 2
        elif args.command == "status":
            result = runtime.status(runtime.Task(args.task))
        elif args.command == "hook":
            from workflow.hooks import main as hook_main
            return hook_main(args.task)
        elif args.command == "render":
            from runpy import run_path
            renderer = run_path(str(ROOT / "docs" / "guide" / "render.py"))
            result = renderer["render"](ROOT)
        else:
            webbrowser.open((ROOT / "HF_WORKFLOW.html").as_uri())
            return 0
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=True))
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
