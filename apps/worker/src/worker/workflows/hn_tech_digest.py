"""Digest tech Hacker News : résumés en français et audio podcast envoyés par email Gmail."""

import asyncio
import html
import re
from datetime import timedelta

import mistralai.workflows as workflows
from pydantic import BaseModel, Field

from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    chat_parse_to_model,
    get_mistral_client,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    connector,
    uses_connectors,
)

gmail = connector("gmail")

HN_API_BASE = "https://hacker-news.firebaseio.com/v0"
CHAT_MODEL = "mistral-medium-latest"
TTS_MODEL = "voxtral-mini-tts-3-0"
FETCH_COUNT = 30
COMMENTS_PER_STORY = 3


class Story(BaseModel):
    id: int
    title: str
    url: str
    score: int = 0
    kids: list[int] = Field(default_factory=list)


class DigestInput(BaseModel):
    recipient: str = Field(description="Adresse email Gmail qui recevra le digest.")
    max_articles: int = Field(default=5, ge=1, le=10)
    voice_id: str = Field(
        default="voice_592",
        description="Voice TTS utilisée pour le podcast (défaut : Marie, français, Voxtral 3).",
    )


class DigestOutput(BaseModel):
    sent: bool
    articles: int
    subject: str = ""
    reason: str | None = None


class TechSelection(BaseModel):
    indices: list[int] = Field(
        description="Indices des actualités tech, dans l'ordre d'importance."
    )


class SummaryEntry(BaseModel):
    index: int = Field(description="Index de l'actualité dans la liste fournie.")
    summary: str = Field(description="Résumé en français, 2 à 4 phrases, fidèle au contenu.")


class Summaries(BaseModel):
    articles: list[SummaryEntry]


class ArticleSummary(BaseModel):
    title: str
    url: str
    summary: str


class StoryContext(BaseModel):
    title: str
    url: str
    comments: list[str]


def stories_by_indices(
    stories: list[Story], indices: list[int], max_articles: int
) -> list[Story]:
    selected: list[Story] = []
    seen: set[int] = set()
    for index in indices:
        if index < 0 or index >= len(stories):
            continue
        story = stories[index]
        if story.id in seen:
            continue
        seen.add(story.id)
        selected.append(story)
        if len(selected) >= max_articles:
            break
    return selected


def summaries_from_entries(
    stories: list[Story], entries: list[SummaryEntry]
) -> list[ArticleSummary]:
    summaries: list[ArticleSummary] = []
    for entry in entries:
        if entry.index < 0 or entry.index >= len(stories):
            continue
        story = stories[entry.index]
        summaries.append(
            ArticleSummary(title=story.title, url=story.url, summary=entry.summary)
        )
    return summaries


def render_email_body(summaries: list[ArticleSummary]) -> str:
    lines = [
        "Bonjour,",
        "",
        "Voici les actualités tech de la page d'accueil de Hacker News.",
        "Un audio podcast (MP3) présentant les titres est joint à cet email.",
        "",
    ]
    for position, article in enumerate(summaries, start=1):
        lines.append(f"{position}. {article.title}")
        lines.append(f"   {article.url}")
        lines.append(f"   {article.summary}")
        lines.append("")
    lines.append("À bientôt !")
    return "\n".join(lines)


def _strip_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


@workflows.activity(
    name="hn-fetch-top-stories", start_to_close_timeout=timedelta(seconds=60)
)
async def fetch_hackernews_stories() -> list[Story]:
    import httpx

    async with httpx.AsyncClient(base_url=HN_API_BASE, timeout=15) as client:
        response = await client.get("/topstories.json")
        response.raise_for_status()
        item_ids = response.json()[:FETCH_COUNT]

        async def fetch_item(item_id: int) -> Story | None:
            item_response = await client.get(f"/item/{item_id}.json")
            item_response.raise_for_status()
            item = item_response.json()
            if not item or item.get("type") != "story" or not item.get("title"):
                return None
            return Story(
                id=item_id,
                title=item["title"],
                url=item.get("url")
                or f"https://news.ycombinator.com/item?id={item_id}",
                score=item.get("score") or 0,
                kids=item.get("kids") or [],
            )

        fetched = await asyncio.gather(*(fetch_item(item_id) for item_id in item_ids))
    return [story for story in fetched if story is not None]


@workflows.activity(
    name="hn-select-tech-stories", start_to_close_timeout=timedelta(seconds=60)
)
async def select_tech_stories(stories: list[Story], max_articles: int) -> list[Story]:
    catalog = "\n".join(f"[{index}] {story.title}" for index, story in enumerate(stories))
    prompt = (
        "Voici la page d'accueil de Hacker News. Sélectionne uniquement les actualités du "
        "secteur tech (logiciels, IA, cybersécurité, matériel, startups tech, spatial, "
        "recherche numérique). Exclue les blogs personnels, les récits non techniques, les "
        "questions et tout sujet hors tech (cuisine, voyage, sport, finance personnelle...).\n"
        f"Réponds avec les indices des actualités tech retenues, dans l'ordre d'importance "
        f"(maximum {max_articles}).\n\n{catalog}"
    )
    request = ChatCompletionRequest(
        model=CHAT_MODEL, messages=[UserMessage(content=prompt)]
    )
    selection = await chat_parse_to_model(TechSelection, request)
    return stories_by_indices(stories, selection.indices, max_articles)


@workflows.activity(
    name="hn-summarize-stories", start_to_close_timeout=timedelta(seconds=120)
)
async def summarize_stories(stories: list[Story]) -> list[ArticleSummary]:
    import httpx

    contexts: list[StoryContext] = []
    async with httpx.AsyncClient(base_url=HN_API_BASE, timeout=15) as client:
        for story in stories:
            comments: list[str] = []
            for kid in story.kids[:COMMENTS_PER_STORY]:
                comment_response = await client.get(f"/item/{kid}.json")
                comment_response.raise_for_status()
                comment = comment_response.json()
                if comment and comment.get("text"):
                    comments.append(_strip_html(comment["text"]))
            contexts.append(
                StoryContext(title=story.title, url=story.url, comments=comments)
            )

    blocks = []
    for index, context in enumerate(contexts):
        blocks.append(
            f"Actualité [{index}]\nTitre: {context.title}\nURL: {context.url}\n"
            f"Commentaires: {' | '.join(context.comments) if context.comments else '(aucun)'}"
        )
    prompt = (
        "Tu es un rédacteur tech. Pour chaque actualité Hacker News ci-dessous, écris un "
        "résumé en français de 2 à 4 phrases, fidèle au titre et aux commentaires, sans "
        "inventer de faits. Si les commentaires sont absents, résume prudemment à partir du "
        "titre. Réponds avec l'index de chaque actualité et son résumé.\n\n"
        + "\n\n".join(blocks)
    )
    request = ChatCompletionRequest(
        model=CHAT_MODEL, messages=[UserMessage(content=prompt)]
    )
    result = await chat_parse_to_model(Summaries, request)
    return summaries_from_entries(stories, result.articles)


@workflows.activity(
    name="hn-write-podcast-script", start_to_close_timeout=timedelta(seconds=60)
)
async def write_podcast_script(summaries: list[ArticleSummary]) -> str:
    client = get_mistral_client()
    lines = "\n".join(f"- {article.title} : {article.summary}" for article in summaries)
    prompt = (
        "Écris le script d'un court podcast en français (1 à 2 minutes, environ 220 mots) "
        "présentant ces actualités tech. Ton dynamique et clair, avec une introduction qui "
        "annonce le digest et une conclusion. Texte à l'oral uniquement, sans didascalies.\n\n"
        + lines
    )
    response = await client.chat.complete_async(
        model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}]
    )
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise workflows.WorkflowError("empty_podcast_script", non_retryable=True)
    return content


@workflows.activity(
    name="hn-generate-podcast-audio", start_to_close_timeout=timedelta(seconds=180)
)
async def generate_podcast_audio(script: str, voice_id: str) -> str:
    client = get_mistral_client()
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=script,
        voice_id=voice_id,
        response_format="mp3",
    )
    audio = response.audio_data
    if not audio:
        raise workflows.WorkflowError("empty_tts_audio", non_retryable=True)
    return audio


@workflows.activity(
    name="hn-send-digest-email",
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy_max_attempts=1,
)
async def send_digest_email(
    recipient: str,
    subject: str,
    body: str,
    audio_base64: str,
    gmail_client: ConnectorClient = Depends(gmail),
) -> None:
    await gmail_client.call_tool(
        tool_name="send_email",
        arguments={
            "to": [recipient],
            "subject": subject,
            "body": body,
            "attachments": [
                {
                    "content": audio_base64,
                    "filename": "digest-tech-hackernews.mp3",
                    "mimeType": "audio/mpeg",
                }
            ],
        },
    )


@workflows.workflow.define(name="hn-tech-digest", on_behalf_of=True)
@uses_connectors(gmail)
class HnTechDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: DigestInput) -> DigestOutput:
        stories = await fetch_hackernews_stories()
        tech_stories = await select_tech_stories(stories, input.max_articles)
        if not tech_stories:
            return DigestOutput(
                sent=False,
                articles=0,
                reason="Aucune actualité tech détectée sur la page d'accueil de Hacker News.",
            )
        summaries = await summarize_stories(tech_stories)
        script = await write_podcast_script(summaries)
        audio_base64 = await generate_podcast_audio(script, input.voice_id)
        subject = f"Digest tech Hacker News — {len(summaries)} actualités"
        body = render_email_body(summaries)
        await send_digest_email(input.recipient, subject, body, audio_base64)
        return DigestOutput(sent=True, articles=len(summaries), subject=subject)
