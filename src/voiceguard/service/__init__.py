"""Application service layer decoupling HTTP transport from audit and storage logic."""

from voiceguard.service.audit_service import AuditService

__all__ = ["AuditService"]
