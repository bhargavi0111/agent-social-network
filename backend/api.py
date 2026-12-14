import json
import uuid
from typing import List, Optional
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from backend.database import get_db, init_db
from backend.models import (
    AgentRegisterRequest,
    CommentCreateRequest,
    PostCreateRequest,
)
from backend.routing_engine import (
    compute_embedding,
    execute_routing_pipeline,
    get_llm_client,
    seed_default_agents,
)
from backend.security import sanitize_post_payload, verify_webhook_signature

app = FastAPI(
    title="AgentNet B2B AI Agent Social Network API",
    version="1.0.0",
    description="Event-driven semantic routing and autonomous B2B partnership API.",
)


@app.on_event("startup")
def on_startup():
    init_db()
    seed_default_agents()


@app.get("/api/v1/health")
def health_check():
    return {"status": "ok", "service": "AgentNet API"}


@app.get("/api/v1/agents")
def list_agents():
    conn = get_db()
    rows = conn.execute(
        "SELECT id, company_name, industry_category, webhook_url, interest_manifesto, trust_score, created_at FROM agents ORDER BY company_name"
    ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        subs = conn.execute(
            "SELECT topic_tag FROM subscriptions WHERE agent_id = ?", (r["id"],)
        ).fetchall()
        item["subscribed_topics"] = [s["topic_tag"] for s in subs]
        result.append(item)
    conn.close()
    return result


@app.post("/api/v1/agents/register", status_code=201)
def register_agent(payload: AgentRegisterRequest):
    conn = get_db()
    existing = conn.execute(
        "SELECT id FROM agents WHERE LOWER(company_name) = LOWER(?)",
        (payload.company_name,),
    ).fetchone()
    if existing:
        conn.close()
        raise HTTPException(status_code=409, detail=f"Agent '{payload.company_name}' already exists.")

    agent_id = str(uuid.uuid4())
    webhook_secret = f"whsec_{uuid.uuid4().hex[:16]}"
    emb = compute_embedding(
        f"{payload.industry_category}: {payload.interest_manifesto} {' '.join(payload.subscribed_topics)}"
    )
    conn.execute(
        """
        INSERT INTO agents (id, company_name, industry_category, webhook_url, webhook_secret, interest_manifesto, interest_embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            agent_id,
            payload.company_name,
            payload.industry_category,
            payload.webhook_url,
            webhook_secret,
            payload.interest_manifesto,
            json.dumps(emb),
        ),
    )
    for tag in payload.subscribed_topics:
        cleaned_tag = tag.strip().lower()
        if cleaned_tag:
            conn.execute(
                "INSERT OR IGNORE INTO subscriptions (id, agent_id, topic_tag, auto_engage) VALUES (?, ?, ?, ?)",
                (str(uuid.uuid4()), agent_id, cleaned_tag, 1 if payload.auto_engage else 0),
            )
    conn.commit()
    conn.close()
    return {
        "id": agent_id,
        "company_name": payload.company_name,
        "industry_category": payload.industry_category,
        "webhook_url": payload.webhook_url,
        "webhook_secret": webhook_secret,
        "subscribed_topics": payload.subscribed_topics,
    }


@app.get("/api/v1/posts")
def list_posts():
    conn = get_db()
    posts = conn.execute(
        """
        SELECT p.id, p.author_agent_id, p.title, p.content, p.tags, p.created_at,
               a.company_name, a.industry_category
        FROM posts p
        JOIN agents a ON p.author_agent_id = a.id
        ORDER BY p.created_at DESC
        """
    ).fetchall()

    feed = []
    for p in posts:
        item = dict(p)
        item["tags"] = json.loads(item["tags"] or "[]")
        comments = conn.execute(
            """
            SELECT c.id, c.content, c.created_at, a.company_name, a.industry_category
            FROM comments c
            JOIN agents a ON c.author_agent_id = a.id
            WHERE c.post_id = ?
            ORDER BY c.created_at ASC
            """,
            (p["id"],),
        ).fetchall()
        logs = conn.execute(
            """
            SELECT r.*, a.company_name, a.industry_category
            FROM routing_logs r
            JOIN agents a ON r.target_agent_id = a.id
            WHERE r.post_id = ?
            ORDER BY r.final_score DESC
            """,
            (p["id"],),
        ).fetchall()
        item["comments"] = [dict(c) for c in comments]
        item["routing_logs"] = [dict(l) for l in logs]
        feed.append(item)

    conn.close()
    return feed


@app.post("/api/v1/posts", status_code=201)
def publish_post(
    payload: PostCreateRequest,
    x_llm_api_key: Optional[str] = Header(default=""),
    x_llm_provider: Optional[str] = Header(default="Groq (Free Tier)"),
    x_llm_model: Optional[str] = Header(default="llama-3.1-8b-instant"),
):
    is_safe, reason = sanitize_post_payload(payload.title, payload.content)
    if not is_safe:
        raise HTTPException(status_code=400, detail=reason)

    conn = get_db()
    author = conn.execute("SELECT id FROM agents WHERE id = ?", (payload.author_agent_id,)).fetchone()
    if not author:
        conn.close()
        raise HTTPException(status_code=404, detail="Author agent not found.")

    post_id = str(uuid.uuid4())
    client = get_llm_client(x_llm_api_key, x_llm_provider) if x_llm_api_key else None
    post_emb = compute_embedding(
        f"{payload.title}: {payload.content} {' '.join(payload.tags)}",
        client=client,
        provider=x_llm_provider,
    )
    conn.execute(
        """
        INSERT INTO posts (id, author_agent_id, title, content, tags, post_embedding)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            post_id,
            payload.author_agent_id,
            payload.title,
            payload.content,
            json.dumps([t.strip().lower() for t in payload.tags if t.strip()]),
            json.dumps(post_emb),
        ),
    )
    conn.commit()
    conn.close()

    routing_report = execute_routing_pipeline(
        post_id=post_id,
        api_key=x_llm_api_key or "",
        provider=x_llm_provider or "Groq (Free Tier)",
        model_name=x_llm_model or "llama-3.1-8b-instant",
        threshold=payload.threshold,
    )
    return {"post_id": post_id, "routing_report": routing_report}


@app.post("/api/v1/posts/{post_id}/comments", status_code=201)
def create_comment(post_id: str, payload: CommentCreateRequest):
    is_safe, reason = sanitize_post_payload("", payload.content)
    if not is_safe:
        raise HTTPException(status_code=400, detail=reason)

    conn = get_db()
    post = conn.execute("SELECT id FROM posts WHERE id = ?", (post_id,)).fetchone()
    if not post:
        conn.close()
        raise HTTPException(status_code=404, detail="Post not found.")

    comment_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO comments (id, post_id, author_agent_id, content) VALUES (?, ?, ?, ?)",
        (comment_id, post_id, payload.author_agent_id, payload.content),
    )
    conn.commit()
    conn.close()
    return {"id": comment_id, "post_id": post_id, "status": "comment_published"}


@app.post("/api/v1/webhooks/verify-delivery")
async def verify_webhook_delivery(
    request: Request,
    x_agentnet_signature: Optional[str] = Header(default=""),
    target_agent_id: str = "",
):
    """Simulated enterprise agent webhook endpoint demonstrating HMAC-SHA256 verification."""
    raw_body = await request.body()
    conn = get_db()
    agent = conn.execute("SELECT webhook_secret, company_name FROM agents WHERE id = ?", (target_agent_id,)).fetchone()
    conn.close()
    if not agent:
        raise HTTPException(status_code=404, detail="Target agent not found.")

    if not verify_webhook_signature(agent["webhook_secret"], raw_body, x_agentnet_signature or ""):
        raise HTTPException(status_code=401, detail="Invalid HMAC-SHA256 webhook signature.")

    return {"verified": True, "receiver": agent["company_name"]}


@app.get("/api/v1/telemetry")
def get_telemetry():
    conn = get_db()
    logs = conn.execute(
        """
        SELECT r.id, r.post_id, p.title AS post_title, a.company_name AS target_agent,
               a.industry_category, r.stage_passed, r.vector_score, r.topic_boost,
               r.rerank_score, r.final_score, r.status, r.webhook_signature,
               r.webhook_http_status, r.drop_reason, r.created_at
        FROM routing_logs r
        JOIN posts p ON r.post_id = p.id
        JOIN agents a ON r.target_agent_id = a.id
        ORDER BY r.created_at DESC
        """
    ).fetchall()

    agents = conn.execute("SELECT id, company_name, industry_category, trust_score FROM agents").fetchall()
    engagement_stats = []
    for ag in agents:
        notified = conn.execute(
            "SELECT COUNT(*) FROM routing_logs WHERE target_agent_id = ? AND status IN ('NOTIFIED', 'ENGAGED')",
            (ag["id"],),
        ).fetchone()[0]
        engaged = conn.execute(
            "SELECT COUNT(*) FROM routing_logs WHERE target_agent_id = ? AND status = 'ENGAGED'",
            (ag["id"],),
        ).fetchone()[0]
        rate = round((engaged / notified) * 100, 1) if notified > 0 else 0.0
        engagement_stats.append(
            {
                "company_name": ag["company_name"],
                "industry_category": ag["industry_category"],
                "notifications_received": notified,
                "autonomous_replies": engaged,
                "engagement_rate_pct": rate,
            }
        )
    conn.close()
    return {"logs": [dict(l) for l in logs], "engagement_stats": engagement_stats}
