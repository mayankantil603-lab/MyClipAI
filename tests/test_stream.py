import subprocess, tempfile, threading
from pathlib import Path
from unittest.mock import patch
import numpy as np
from myclip.core import stream,render
from myclip.core.models import Clip,MediaInfo,Word,CAPTION_STYLES
from myclip.core.captions import build_ass

def test_stream():
    info = MediaInfo(2,960,540,10,False)
    with patch.object(stream.faces,"Detector") as det, patch.object(stream.ffmpeg,"raw_frames",return_value=[np.zeros((540,960,3),np.uint8)]):
        det.return_value.detect.return_value=[(60,40,55,60,1),(825,40,50,60,1)]
        masks,boxes,mode,_=stream.inspect("",Clip(0,2),info,threading.Event(),"I went to college with my friend",[])
        assert len(boxes)==2 and mode=="talk"
    assert stream.classify("GTA mission",0,False)[0]=="facecam"
    with tempfile.TemporaryDirectory() as tmp:
        ass=build_ass([Word(0,.4,"Hey!"),Word(.3,.5,"Buddy")],0,1,360,640,CAPTION_STYLES["Bold"],.15,credit="Test")
        assert "By Test" in ass and "0:00:00.30,Cap" in ass
        Path(tmp,"c.ass").write_text(ass,encoding="utf8")
        for layout in ("talk","facecam"):
            for n in (1,2):
                fc=render.video_filter(layout,360,640,.99,None,masks[0],info,masks[:n],boxes[:n])
                src="color=black:s=960x540:r=10,drawbox=x=475:y=0:w=10:h=540:color=white:t=fill"
                raw=subprocess.check_output(["ffmpeg","-v","error","-f","lavfi","-i",src,"-filter_complex",
                    fc+";[v]subtitles=c.ass[out]","-map","[out]","-frames:v","1","-pix_fmt","gray","-f","rawvideo","-"],cwd=tmp)
                frame=np.frombuffer(raw,np.uint8).reshape(640,360)
                assert frame[570:605,145:174].max()>80
                if layout=="facecam":
                    assert abs(np.where(frame[380]>128)[0].mean()-180)<3

if __name__=="__main__":
    test_stream()
    print("Four layouts passed")
