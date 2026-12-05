"""Clips and chart images from VIDEO_ROOT. FileResponse answers Range requests, which
phones need to play video."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from . import Ctx, ctx

router = APIRouter()
SERVED = ("clips", "charts")  # only these folders under VIDEO_ROOT


@router.get("/media/{path:path}")
def media(path: str, c: Ctx = Depends(ctx)):
    root = c.cfg.video_root.resolve()
    p = (root / path).resolve()
    if not any(p.is_relative_to(root / d) for d in SERVED) or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "public, max-age=300"})
