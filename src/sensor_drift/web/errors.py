"""Typed HTTP/API exceptions and Flask JSON error handlers."""

from __future__ import annotations

from flask import Flask, jsonify


class ApiError(Exception):
    """Domain or request-validation exception mapped to a JSON HTTP response."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def register_error_handlers(app: Flask) -> None:
    """Attach JSON error handlers to the Flask application instance."""

    @app.errorhandler(ApiError)
    def _handle_api_error(exc: ApiError):
        return jsonify({"error": exc.message}), exc.status_code
