"""Headless job runner. Progress goes to stderr and the result to stdout."""
import argparse, contextlib, json, sys, threading

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--streamer",default="")
    p.add_argument("--layout",choices=["auto","talk","facecam","fit"],default="auto")
    p.add_argument("--count",type=int,choices=range(1,51),default=4)
    p.add_argument("--out",default="")
    args = p.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from myclip.core import engine
            cfg = engine.JobConfig(args.source,streamer=args.streamer,clip_count=args.count,
                                   output_dir=args.out,stream_layout=args.layout,
                                   framing="Fit" if args.layout=="fit" else "Auto")
            result = engine.run(cfg,None,lambda stage,f,msg: print(stage,msg,file=sys.stderr),threading.Event())
        print(json.dumps(dict(folder=result.folder,warnings=result.warnings,
              clips=[engine.clip_record(c,result.folder) for c in result.clips])))
        return 0 if result.clips else 1
    except Exception as exc:
        print(json.dumps({"error":str(exc)}))
        return 1

if __name__=="__main__":
    sys.exit(main())
