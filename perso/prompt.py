import random

TEMPLATE = """Instruction:
Translate the following text from {src_lang} to {tgt_lang}. Ensure that the meaning is preserved, and the translation sounds natural. Do not send the {src_lang} text back in the response, generate only the translation and nothing more.

{src_lang}: {src_text}
{tgt_lang}: """

# AfriScience-MT's sentence-level few-shot prompt ("Template 5", Prompt
# Template 1f), with "scientific text" changed to "text" for agric/civic.
# There is no glossary, so that section is left out, as the template allows.
FEW_SHOT_INSTRUCTION = """Instruction:
Translate the following text from {src_lang} to {tgt_lang}, using both the provided examples and glossary (if provided) for consistency. Do not send the {src_lang} text back in the response, generate only the translation and nothing more.
Translation examples:
{examples}
Now generate the {tgt_lang} translation of the following {src_lang} text:"""

FEW_SHOT_EXAMPLE = """{number}. {src_lang}: {src_text}
{tgt_lang}: {tgt_text}"""

# AfriScience-MT's sentence-level in-context setup: 10 examples sampled at
# random from the training split of the test set's domain.
DEFAULT_FEW_SHOT = 10
FEW_SHOT_SEED = 42

LANGUAGE_NAMES = {
    "en": "English",
    "ha": "Hausa",
    "ig": "Igbo",
    "yo": "Yoruba",
    "guz": "Gusii",
    "kam": "Kamba",
    "luy": "Luhya",
    "so": "Somali"
}

def build_prompt(src_lang, tgt_lang, src_text):
    """
    Build a prompt for translation from source language to target language.
    """
    return TEMPLATE.format(
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        src_text=src_text
    )

def build_chat_messages(src_lang, tgt_lang, src_text):
    """
    Wrap the translation prompt as a single user turn. Takes the project's
    short language codes ("en", "ha", ...).
    """
    return [{
        "role": "user",
        "content": build_prompt(
            LANGUAGE_NAMES[src_lang],
            LANGUAGE_NAMES[tgt_lang],
            src_text
        )
    }]

def sample_few_shot_examples(example_pool, src_lang, tgt_lang, index, shots):
    """
    Draw `shots` (source, target) examples for the test sentence at position
    `index`. Each sentence gets its own draw, seeded by its position, so
    reruns and different models see the same examples.
    """
    rng = random.Random(f"{FEW_SHOT_SEED}-{src_lang}-{tgt_lang}-{index}")
    return rng.sample(example_pool, shots)

def build_few_shot_messages(src_lang, tgt_lang, src_text, examples):
    """
    Few-shot prompt laid out as in AfriScience-MT's Prompt Example 1: the
    instruction and numbered (source, target) examples as the system turn,
    and the template's last two lines ("{src_lang}: {text}" and
    "{tgt_lang}:") as the user turn. (Prompt Example 1 sends the bare
    sentence, which some instruct models just echo back.) Takes short
    language codes.
    """
    src_name = LANGUAGE_NAMES[src_lang]
    tgt_name = LANGUAGE_NAMES[tgt_lang]

    numbered = "\n".join(
        FEW_SHOT_EXAMPLE.format(
            number=i,
            src_lang=src_name,
            tgt_lang=tgt_name,
            src_text=example_src,
            tgt_text=example_tgt
        )
        for i, (example_src, example_tgt) in enumerate(examples, start=1)
    )

    return [
        {
            "role": "system",
            "content": FEW_SHOT_INSTRUCTION.format(
                src_lang=src_name,
                tgt_lang=tgt_name,
                examples=numbered
            )
        },
        {"role": "user", "content": f"{src_name}: {src_text}\n{tgt_name}:"}
    ]

def build_few_shot_text(src_lang, tgt_lang, src_text, examples):
    """
    The same few-shot prompt as plain text, for base (non-instruct) models,
    which don't follow chat turns: AfriScience-MT's template 5 as written,
    ending in "{tgt_lang}:" so the model completes the translation.
    """
    system, user = build_few_shot_messages(
        src_lang, tgt_lang, src_text, examples
    )

    return f"{system['content']}\n{user['content']}"

def build_chat_prompt(tokenizer, src_lang, tgt_lang, src_text, template_kwargs):
    """
    Chat-formatted prompt text, ending where the model's translation starts.
    """
    return tokenizer.apply_chat_template(
        build_chat_messages(src_lang, tgt_lang, src_text),
        add_generation_prompt=True,
        tokenize=False,
        **template_kwargs
    )