from typing import List, Dict, Optional

def filter_faqs(
    faqs: List[Dict],
    topic_bn: Optional[str],
    difficulty_bn: Optional[str] = None,
) -> List[Dict]:
    """
    Metadata filtering by topic + optional difficulty. If topic/difficulty are
    empty or None, returns the original list.
    """
    any_value = {None, "", "সব", "…İ,…İª"}
    subset = faqs if topic_bn in any_value else [x for x in faqs if x.get("topic_bn") == topic_bn]
    if difficulty_bn not in any_value:
        subset = [x for x in subset if x.get("difficulty_bn") == difficulty_bn]
    return subset
