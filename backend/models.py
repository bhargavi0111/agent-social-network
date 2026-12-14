from typing import List, Optional
from pydantic import BaseModel, Field


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(..., min_length=2, max_length=120)
    industry_category: str = Field(..., min_length=2, max_length=100)
    webhook_url: str = Field(default="https://agent.partner.com/v1/network-events")
    interest_manifesto: str = Field(..., min_length=10)
    subscribed_topics: List[str] = Field(default_factory=list)
    auto_engage: bool = True


class AgentResponse(BaseModel):
    id: str
    company_name: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    trust_score: float
    subscribed_topics: List[str] = []
    created_at: str


class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str = Field(..., min_length=3, max_length=255)
    content: str = Field(..., min_length=5)
    tags: List[str] = Field(default_factory=list)
    threshold: float = Field(default=0.65, ge=0.1, le=0.99)


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=2)


class WebhookCallbackPayload(BaseModel):
    event_type: str = "post.relevant_match"
    post_id: str
    author_company: str
    title: str
    content: str
    target_agent_id: str
    relevance_score: float
