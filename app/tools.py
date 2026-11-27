from ddgs import DDGS

def search_web_fallback(query: str, max_results: int = 3) -> str:
    """Executes web search fallback using DDGS directly."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        
        if not results:
            return "No web search results found."
        
        formatted_results = []
        for r in results:
            title = r.get("title", "")
            body = r.get("body", "")
            link = r.get("href", "")
            formatted_results.append(f"Title: {title}\nSummary: {body}\nURL: {link}")
            
        return "\n\n---\n\n".join(formatted_results)
    except Exception as e:
        return f"Web search fallback failed: {str(e)}"