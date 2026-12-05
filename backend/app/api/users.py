"""User profile and password management endpoints."""

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..core.logging import get_logger
from ..core.security import hash_password, verify_password
from ..database.session import get_db
from ..models.user import User
from ..schemas.auth import UserResponse
from ..schemas.user import PasswordChangeRequest, UserUpdateRequest
from .deps import get_current_user


router = APIRouter(prefix="/users", tags=["User Profile"])
logger = get_logger(__name__)


@router.get("/me", response_model=UserResponse)
def read_profile(current_user: User = Depends(get_current_user)):
    return UserResponse.model_validate(current_user)


@router.put("/me", response_model=UserResponse)
def update_profile(
    payload: UserUpdateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    normalized_email = payload.email.lower().strip()
    if normalized_email != current_user.email:
        conflict = (
            db.query(User)
            .filter(User.email == normalized_email, User.id != current_user.id)
            .first()
        )
        if conflict:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This email address is already registered to another account.",
            )

    current_user.full_name = payload.full_name.strip()
    current_user.email = normalized_email
    current_user.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(current_user)
    logger.info("Profile updated for user_id=%s", current_user.id)
    return UserResponse.model_validate(current_user)


@router.put("/me/password")
def change_password(
    payload: PasswordChangeRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not verify_password(payload.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    current_user.password_hash = hash_password(payload.new_password)
    current_user.updated_at = datetime.now(timezone.utc)
    db.commit()
    logger.info("Password changed for user_id=%s", current_user.id)
    return {"message": "Password updated successfully."}
