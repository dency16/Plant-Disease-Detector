"""
User-Scoped Scan History Routes (/api/history).
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from app.db import (
    clear_user_history,
    delete_user_history_item,
    get_user_history_item,
    list_user_history,
)
from app.services.auth import get_required_current_user

router = APIRouter(prefix="/history", tags=["Prediction History"])


class HistoryItem(BaseModel):
    id: int
    filename: str
    plant: str
    plant_confidence: Optional[float] = None
    disease: str
    predicted_class: str
    status: str
    confidence: float
    severity: str
    is_low_confidence: bool
    language: str
    image_thumbnail_b64: Optional[str] = None
    created_at: str
    result: Dict[str, Any]


class HistoryListResponse(BaseModel):
    items: List[HistoryItem]
    total: int


class DeleteResponse(BaseModel):
    deleted: bool
    deleted_count: int


@router.get("", response_model=HistoryListResponse)
async def get_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: Dict[str, Any] = Depends(get_required_current_user),
):
    items, total = list_user_history(
        user_id=current_user["id"],
        limit=limit,
        offset=offset,
    )
    return HistoryListResponse(items=items, total=total)


@router.get("/{record_id}", response_model=HistoryItem)
async def get_history_detail(
    record_id: int,
    current_user: Dict[str, Any] = Depends(get_required_current_user),
):
    item = get_user_history_item(user_id=current_user["id"], record_id=record_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="History record not found.",
        )
    return item


@router.delete("/{record_id}", response_model=DeleteResponse)
async def delete_history_entry(
    record_id: int,
    current_user: Dict[str, Any] = Depends(get_required_current_user),
):
    removed = delete_user_history_item(user_id=current_user["id"], record_id=record_id)
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="History record not found.",
        )
    return DeleteResponse(deleted=True, deleted_count=1)


@router.delete("", response_model=DeleteResponse)
async def clear_history(current_user: Dict[str, Any] = Depends(get_required_current_user)):
    count = clear_user_history(user_id=current_user["id"])
    return DeleteResponse(deleted=True, deleted_count=count)
