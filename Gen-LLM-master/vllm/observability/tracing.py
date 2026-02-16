"""
LangSmith Tracing Integration for vLLM
Non-invasive middleware for request tracing and monitoring
"""

import os
import time
import asyncio
import functools
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import threading
import json

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

# Try importing LangSmith
try:
    from langsmith import Client
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    Client = None


# Medical query detection
MEDICAL_KEYWORDS = frozenset([
    "symptom", "symptoms", "medicine", "medication", "doctor", "hospital",
    "pain", "treatment", "diagnosis", "prescription", "health", "disease",
    "drug", "dose", "dosage", "side effect", "allergy", "surgery", "medical",
    "fever", "headache", "nausea", "infection", "blood pressure", "diabetes",
    "cancer", "heart", "pregnancy", "vaccine", "antibiotic", "emergency",
])


@dataclass
class RequestTrace:
    """Single request trace record"""
    request_id: str
    timestamp: str
    endpoint: str
    method: str
    latency_ms: float
    status_code: int
    is_medical: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    error: Optional[str] = None


@dataclass
class TracingStats:
    """Aggregated tracing statistics"""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    medical_requests: int = 0
    general_requests: int = 0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    
    def to_dict(self) -> Dict:
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "medical_requests": self.medical_requests,
            "general_requests": self.general_requests,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }


class TracingManager:
    """Manages request tracing and LangSmith integration"""
    
    def __init__(self, max_traces: int = 1000):
        self.enabled = False
        self.client: Optional[Client] = None
        self.traces: deque = deque(maxlen=max_traces)
        self.latencies: deque = deque(maxlen=max_traces)
        self._lock = threading.Lock()
        self._stats = TracingStats()
    
    def init(self) -> bool:
        """Initialize LangSmith client"""
        if not LANGSMITH_AVAILABLE:
            print("[Observability] LangSmith not installed. pip install langsmith")
            return False
        
        api_key = os.getenv("LANGSMITH_API_KEY")
        if not api_key:
            print("[Observability] LANGSMITH_API_KEY not set. Tracing disabled.")
            return False
        
        try:
            self.client = Client(api_key=api_key)
            self.enabled = True
            print("[Observability] LangSmith tracing enabled")
            return True
        except Exception as e:
            print(f"[Observability] Failed to init LangSmith: {e}")
            return False
    
    def is_medical_query(self, text: str) -> bool:
        """Detect if query is medical-related"""
        if not text:
            return False
        text_lower = text.lower()
        return any(kw in text_lower for kw in MEDICAL_KEYWORDS)
    
    def record_trace(self, trace: RequestTrace):
        """Record a request trace"""
        with self._lock:
            self.traces.append(trace)
            self.latencies.append(trace.latency_ms)
            
            # Update stats
            self._stats.total_requests += 1
            if trace.status_code < 400:
                self._stats.successful_requests += 1
            else:
                self._stats.failed_requests += 1
            
            if trace.is_medical:
                self._stats.medical_requests += 1
            else:
                self._stats.general_requests += 1
            
            self._stats.total_input_tokens += trace.input_tokens
            self._stats.total_output_tokens += trace.output_tokens
            
            # Recalculate latency stats
            if self.latencies:
                self._stats.avg_latency_ms = sum(self.latencies) / len(self.latencies)
                sorted_latencies = sorted(self.latencies)
                p95_idx = int(len(sorted_latencies) * 0.95)
                self._stats.p95_latency_ms = sorted_latencies[min(p95_idx, len(sorted_latencies)-1)]
    
    def get_stats(self) -> TracingStats:
        """Get current tracing statistics"""
        with self._lock:
            return TracingStats(
                total_requests=self._stats.total_requests,
                successful_requests=self._stats.successful_requests,
                failed_requests=self._stats.failed_requests,
                medical_requests=self._stats.medical_requests,
                general_requests=self._stats.general_requests,
                avg_latency_ms=self._stats.avg_latency_ms,
                p95_latency_ms=self._stats.p95_latency_ms,
                total_input_tokens=self._stats.total_input_tokens,
                total_output_tokens=self._stats.total_output_tokens,
            )
    
    def get_recent_traces(self, limit: int = 100) -> list:
        """Get recent traces"""
        with self._lock:
            traces = list(self.traces)[-limit:]
            return [
                {
                    "request_id": t.request_id,
                    "timestamp": t.timestamp,
                    "endpoint": t.endpoint,
                    "latency_ms": t.latency_ms,
                    "status_code": t.status_code,
                    "is_medical": t.is_medical,
                }
                for t in traces
            ]


# Global tracing manager
_manager: Optional[TracingManager] = None


def init_tracing() -> bool:
    """Initialize global tracing manager"""
    global _manager
    _manager = TracingManager()
    return _manager.init()


def get_tracing_stats() -> Dict:
    """Get current tracing statistics"""
    if _manager:
        return _manager.get_stats().to_dict()
    return {}


def trace_request(func: Callable) -> Callable:
    """Decorator to trace async request handlers"""
    @functools.wraps(func)
    async def wrapper(request, *args, **kwargs):
        if not _manager or not _manager.enabled:
            return await func(request, *args, **kwargs)
        
        start_time = time.time()
        request_id = str(id(request))
        
        # Extract query for medical detection
        query_text = ""
        is_medical = False
        
        try:
            if hasattr(request, 'messages') and request.messages:
                last_msg = request.messages[-1]
                if hasattr(last_msg, 'content'):
                    query_text = str(last_msg.content) if last_msg.content else ""
                    is_medical = _manager.is_medical_query(query_text)
        except Exception:
            pass
        
        try:
            result = await func(request, *args, **kwargs)
            latency_ms = (time.time() - start_time) * 1000
            
            # Extract token counts if available
            input_tokens = 0
            output_tokens = 0
            if hasattr(result, 'usage') and result.usage:
                input_tokens = getattr(result.usage, 'prompt_tokens', 0)
                output_tokens = getattr(result.usage, 'completion_tokens', 0)
            
            trace = RequestTrace(
                request_id=request_id,
                timestamp=datetime.now().isoformat(),
                endpoint="/v1/chat/completions",
                method="POST",
                latency_ms=latency_ms,
                status_code=200,
                is_medical=is_medical,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            _manager.record_trace(trace)
            
            return result
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            trace = RequestTrace(
                request_id=request_id,
                timestamp=datetime.now().isoformat(),
                endpoint="/v1/chat/completions",
                method="POST",
                latency_ms=latency_ms,
                status_code=500,
                is_medical=is_medical,
                error=str(e),
            )
            _manager.record_trace(trace)
            raise
    
    return wrapper


class TracingMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware for HTTP request tracing"""
    
    async def dispatch(self, request: Request, call_next) -> Response:
        if not _manager:
            return await call_next(request)
        
        start_time = time.time()
        request_id = request.headers.get("X-Request-ID", str(id(request)))
        
        # Only trace API endpoints
        if not request.url.path.startswith("/v1/"):
            return await call_next(request)
        
        try:
            response = await call_next(request)
            latency_ms = (time.time() - start_time) * 1000
            
            trace = RequestTrace(
                request_id=request_id,
                timestamp=datetime.now().isoformat(),
                endpoint=request.url.path,
                method=request.method,
                latency_ms=latency_ms,
                status_code=response.status_code,
            )
            _manager.record_trace(trace)
            
            # Add tracing headers
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Latency-Ms"] = str(int(latency_ms))
            
            return response
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            trace = RequestTrace(
                request_id=request_id,
                timestamp=datetime.now().isoformat(),
                endpoint=request.url.path,
                method=request.method,
                latency_ms=latency_ms,
                status_code=500,
                error=str(e),
            )
            _manager.record_trace(trace)
            raise
