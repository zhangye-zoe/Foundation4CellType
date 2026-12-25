import argparse

def main():
    p=argparse.ArgumentParser(prog="foundation4cell")
    sub=p.add_subparsers(dest="task",required=True)
    s=sub.add_parser("segment")
    s.add_argument("--backend",choices=["hovernet","cellvit","cellvitpp","cellpose"],required=True)
    s.add_argument("--slide",required=True)
    s.add_argument("--out",required=True)
    s.add_argument("--slide-id")
    s.add_argument("--mpp",type=float)
    s.add_argument("--native-json",help="Existing CellViT JSON or trusted HoVer-Net DAT")
    s.add_argument("--native-mpp",type=float,help="Override native output resolution; omit for level-0 imports")
    s.add_argument("--weights")
    s.add_argument("--repo")
    s.add_argument("--patched-slide")
    s.add_argument("--taxonomy")
    s.add_argument("--cellvit-model",choices=["HIPT","SAM"],default="SAM")
    s.add_argument("--device",default="cuda:0")
    s.add_argument("--gpu",type=int,default=0)
    s.add_argument("--batch-size",type=int,default=8)
    s.add_argument("--seg-mpp",type=float,default=.25)
    s.add_argument("--tile-size",type=int,default=1024)
    s.add_argument("--halo",type=int,default=128)
    s.add_argument("--diameter",type=float,default=30.)
    e=sub.add_parser("embed")
    e.add_argument("--slide",required=True)
    e.add_argument("--cells",required=True)
    e.add_argument("--out",required=True)
    e.add_argument("--encoder",default="uni_v2")
    e.add_argument("--mpp",type=float)
    e.add_argument("--fov",type=float,default=56.)
    e.add_argument("--batch-size",type=int,default=32)
    e.add_argument("--device",default="cuda:0")
    e.add_argument("--allow-relocated-slide",action="store_true")
    for task in ("cluster","train","predict"):
        t=sub.add_parser(task)
        t.add_argument("--features",nargs="+",required=True)
        t.add_argument("--out",required=True)
        if task in ("cluster","train"):
            t.add_argument("--seed",type=int,default=42)
        if task=="cluster":
            t.add_argument("--k",type=int,required=True)
        elif task=="train":
            t.add_argument("--labels",required=True)
            t.add_argument("--alpha",type=float,default=.0001)
        else:
            t.add_argument("--model",required=True)
    a=p.parse_args()
    if a.task=="segment":
        from .segment import run
        run(a)
    elif a.task=="embed":
        from .embed import run
        run(a)
    else:
        from . import classify
        getattr(classify,a.task)(a)

if __name__=="__main__":
    main()
