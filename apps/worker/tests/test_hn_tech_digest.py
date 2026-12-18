from worker.workflows.hn_tech_digest import (
    ArticleSummary,
    Story,
    SummaryEntry,
    render_email_body,
    stories_by_indices,
    summaries_from_entries,
)


def _story(item_id: int) -> Story:
    return Story(id=item_id, title=f"Story {item_id}", url=f"https://example.com/{item_id}")


def test_stories_by_indices_keeps_order_dedupes_and_caps() -> None:
    stories = [_story(index) for index in range(5)]
    selected = stories_by_indices(stories, [3, 1, 1, 9, 0], max_articles=2)
    assert [story.id for story in selected] == [3, 1]


def test_stories_by_indices_skips_out_of_range() -> None:
    stories = [_story(0)]
    assert stories_by_indices(stories, [-1, 5], max_articles=5) == []


def test_summaries_from_entries_keeps_source_titles_and_urls() -> None:
    stories = [_story(0), _story(1)]
    entries = [SummaryEntry(index=1, summary="Résumé B."), SummaryEntry(index=7, summary="Hors liste.")]
    summaries = summaries_from_entries(stories, entries)
    assert len(summaries) == 1
    assert summaries[0].title == "Story 1"
    assert summaries[0].url == "https://example.com/1"
    assert summaries[0].summary == "Résumé B."


def test_render_email_body_contains_every_article_and_audio_notice() -> None:
    summaries = [
        ArticleSummary(title="IA générative", url="https://example.com/a", summary="Résumé A."),
        ArticleSummary(title="Cybersécurité", url="https://example.com/b", summary="Résumé B."),
    ]
    body = render_email_body(summaries)
    assert "IA générative" in body
    assert "https://example.com/b" in body
    assert "Résumé A." in body
    assert "MP3" in body
