import argparse
import contextlib
import json
import sys

from ensembleai.service import build_model, load_spec, run_spec, serve


def main(argv=None, model=None):
    parser = argparse.ArgumentParser(prog="ensembleai", description="Run an EnsembleAI pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run a pipeline JSON file once")
    run_parser.add_argument("pipeline", help="Path to a pipeline JSON file")
    run_parser.add_argument("--output", help="Write the run result JSON to this path")

    serve_parser = sub.add_parser("serve", help="Serve a pipeline over HTTP")
    serve_parser.add_argument("pipeline", help="Path to a pipeline JSON file")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    try:
        spec = load_spec(args.pipeline)
        active_model = model if model is not None else build_model(spec)
        if args.command == "run":
            # Agent progress goes to stderr so stdout carries only the result JSON.
            with contextlib.redirect_stdout(sys.stderr):
                result = run_spec(spec, model=active_model)
            rendered = json.dumps(result, indent=2)
            if args.output:
                with open(args.output, "w", encoding="utf-8") as handle:
                    handle.write(rendered)
                    handle.write("\n")
                print(f"Wrote {args.output}", file=sys.stderr)
            else:
                print(rendered)
            if not result.get("ok", True):
                print("Error: pipeline finished with agent or tool errors", file=sys.stderr)
                for item in result.get("errors", []):
                    print(f"Error: {item}", file=sys.stderr)
                return 1
            return 0
        serve(spec, model=active_model, host=args.host, port=args.port)
        return 0
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def console_main():
    sys.exit(main())
