"""Resumable PubMed citation searches for the Arm C collection notebook."""

import json
import re
import time
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from tqdm.auto import tqdm


def fetch(url: str) -> bytes:
    """Throttle requests to the public data services."""
    time.sleep(0.4)
    with urlopen(url, timeout=60) as response:
        return response.read()


def pubmed(endpoint: str, **params) -> bytes:
    """Request a PubMed search or citation batch."""
    query = urlencode({'db': 'pubmed', 'tool': 'cohortx_arm_c', **params})
    return fetch(f'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{endpoint}.fcgi?{query}')


def citation_info(record: ET.Element) -> dict:
    """Extract the fields used for Arm C screening."""
    article = record.find('MedlineCitation/Article')
    accessions = article.findall('DataBankList/DataBank/AccessionNumberList/AccessionNumber')
    ids = {(a.text or '').strip().upper() for a in accessions}
    return {
        'pmid': record.findtext('MedlineCitation/PMID'),
        'pmcid': record.findtext("PubmedData/ArticleIdList/ArticleId[@IdType='pmc']", '').removeprefix('PMC'),
        'title': ''.join(article.find('ArticleTitle').itertext()),
        'publication_type': ' | '.join(p.text for p in article.findall('PublicationTypeList/PublicationType')),
        'nct_ids': sorted(n for n in ids if re.fullmatch(r'NCT[0-9]{8}', n)),
    }


def _save(path: Path, data: dict) -> None:
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data), encoding="utf-8")
    staged.replace(path)


def search_papers(query: str, limit: int, directory: Path, group: str) -> dict:
    """Resume the same PubMed ID list after a timeout or kernel interruption."""
    directory.mkdir(parents=True, exist_ok=True)
    key = sha256(f"{query}|{limit}".encode()).hexdigest()[:12]
    cache = directory / f"pubmed_{key}.json"
    partial = cache.with_suffix(".partial.json")
    if cache.exists():
        result = json.loads(cache.read_text(encoding="utf-8"))
        print(f"{group} · {len(result['papers']):,} cached citations")
        return result

    if partial.exists():
        state = json.loads(partial.read_text(encoding="utf-8"))
    else:
        print(f"{group} · searching PubMed for up to {limit:,} IDs", flush=True)
        result = json.loads(pubmed("esearch", term=query, retmode="json", retmax=limit))
        if "esearchresult" not in result or not result["esearchresult"].get("idlist"):
            raise ValueError(f"PubMed returned no IDs for {group}: {str(result)[:300]}")
        search = result["esearchresult"]
        state = dict(ids=search["idlist"], matches=int(search["count"]), offset=0, papers=[])
        _save(partial, state)

    ids = state["ids"]
    with tqdm(total=len(ids), initial=state["offset"], desc=group, unit="id") as progress:
        for start in range(state["offset"], len(ids), 100):
            batch = ids[start:start + 100]
            try:
                xml = ET.fromstring(pubmed("efetch", id=",".join(batch), retmode="xml"))
                records = xml.findall("PubmedArticle")
                if xml.tag == "ERROR" or xml.find("ERROR") is not None or not records:
                    raise ValueError(xml.findtext("ERROR") or xml.text or "Empty citation batch")
                state["papers"].extend(citation_info(record) for record in records)
            except (OSError, ET.ParseError, ValueError) as exc:
                raise RuntimeError(
                    f"{group} · PubMed failed after {start}/{len(ids)} IDs. "
                    f"Rerun this cell to resume. {exc}"
                ) from exc
            state["offset"] += len(batch)
            _save(partial, state)
            progress.update(len(batch))

    result = dict(query=query, matches=state["matches"], papers=state["papers"])
    _save(cache, result)
    partial.unlink(missing_ok=True)
    return result
