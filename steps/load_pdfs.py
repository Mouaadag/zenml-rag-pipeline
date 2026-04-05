"""Step 1 : Chargement des PDFs.

Charge tous les fichiers PDF d'un répertoire, extrait le texte page par page
avec PyMuPDF (fitz) et retourne une liste de tuples (texte, nom_fichier).
"""

import glob
import logging
import os
from typing import Annotated, List, Tuple

import fitz  # PyMuPDF
from zenml import log_artifact_metadata, step

logger = logging.getLogger(__name__)


@step(enable_cache=True)
def load_pdfs(
    pdf_dir: str,
) -> Annotated[List[Tuple[str, str]], "raw_documents"]:
    """Charge tous les PDFs d'un dossier.

    Args:
        pdf_dir: Chemin vers le dossier contenant les PDFs.

    Returns:
        Liste de tuples (contenu_texte, nom_fichier).

    Raises:
        ValueError: Si aucun PDF n'est trouvé dans le dossier.
    """
    pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))

    if not pdf_files:
        raise ValueError(f"Aucun PDF trouvé dans '{pdf_dir}'")

    documents: List[Tuple[str, str]] = []
    total_pages = 0

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        try:
            doc = fitz.open(pdf_path)
            pages = [str(page.get_text()) for page in doc]
            text = "\n".join(pages)
            num_pages = len(doc)
            doc.close()

            documents.append((text, filename))
            total_pages += num_pages
            logger.info(
                "Chargé : %s — %d pages, %d caractères",
                filename,
                num_pages,
                len(text),
            )
        except Exception as e:
            logger.error("Erreur lors du chargement de %s : %s", filename, e)
            raise

    log_artifact_metadata(
        artifact_name="raw_documents",
        metadata={
            "num_pdfs": len(documents),
            "total_pages": total_pages,
            "total_characters": sum(len(d[0]) for d in documents),
            "pdf_names": [d[1] for d in documents],
        },
    )

    logger.info(
        "%d PDFs chargés — %d pages — %d caractères",
        len(documents),
        total_pages,
        sum(len(d[0]) for d in documents),
    )
    return documents
