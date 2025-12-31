"""
Core Text Humanization Logic
Combines transformer models with rule-based processing
"""

import re
import random
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class TextHumanizer:
    """
    AI Text Humanizer using local models and rule-based enhancements
    """

    def __init__(self, use_model=True):
        """
        Initialize the humanizer

        Args:
            use_model: Whether to use transformer model (set to False for faster, rule-based only)
        """
        self.use_model = use_model
        self.model = None
        self.tokenizer = None
        self.changes = []  # Track changes made during humanization

        # Load model if requested
        if self.use_model:
            self._load_model()

        # Initialize rule-based components
        self._init_humanization_rules()

    def _load_model(self):
        """Load the paraphrasing model"""
        try:
            from transformers import T5ForConditionalGeneration, T5Tokenizer
            logger.info("Loading T5 model for paraphrasing...")

            # Use T5-small for faster inference and lower memory usage
            model_name = "t5-small"
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)

            logger.info("Model loaded successfully!")

        except ImportError:
            logger.warning("Transformers library not available. Using rule-based only.")
            self.use_model = False
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.warning("Falling back to rule-based humanization only")
            self.use_model = False

    def _init_humanization_rules(self):
        """Initialize rule-based humanization components"""

        # Natural transition words/phrases
        self.transitions = {
            'addition': ['Additionally,', 'Furthermore,', 'Moreover,', 'Also,', 'In addition,', 'Besides,'],
            'contrast': ['However,', 'On the other hand,', 'Nevertheless,', 'Conversely,', 'Yet,', 'Still,'],
            'example': ['For example,', 'For instance,', 'Such as', 'Like', 'Specifically,'],
            'result': ['Therefore,', 'Thus,', 'Consequently,', 'As a result,', 'Hence,'],
            'emphasis': ['Indeed,', 'In fact,', 'Actually,', 'Certainly,', 'Notably,'],
            'time': ['Meanwhile,', 'Subsequently,', 'Then,', 'Afterwards,', 'Later,'],
        }

        # Sentence starters to add variety
        self.sentence_starters = [
            "It's worth noting that",
            "Interestingly,",
            "What's important is that",
            "The key point is that",
            "Simply put,",
            "To put it another way,",
            "In essence,",
        ]

        # Words to replace for more natural flow
        self.word_replacements = {
            'utilize': ['use', 'employ', 'apply'],
            'however': ['but', 'yet', 'though', 'although'],
            'therefore': ['so', 'thus', 'hence'],
            'additionally': ['also', 'plus', 'and', 'furthermore'],
            'approximately': ['about', 'around', 'roughly'],
            'demonstrate': ['show', 'prove', 'illustrate'],
            'implement': ['apply', 'use', 'employ'],
            'numerous': ['many', 'several', 'various'],
            'assist': ['help', 'aid', 'support'],
            'obtain': ['get', 'acquire', 'gain'],
            'require': ['need', 'call for', 'demand'],
            'sufficient': ['enough', 'adequate'],
            'commence': ['start', 'begin'],
            'terminate': ['end', 'stop', 'finish'],
        }

        # Contractions for more casual tone
        self.contractions = {
            'do not': "don't",
            'does not': "doesn't",
            'did not': "didn't",
            'is not': "isn't",
            'are not': "aren't",
            'was not': "wasn't",
            'were not': "weren't",
            'have not': "haven't",
            'has not': "hasn't",
            'had not': "hadn't",
            'will not': "won't",
            'would not': "wouldn't",
            'should not': "shouldn't",
            'could not': "couldn't",
            'cannot': "can't",
            'it is': "it's",
            'that is': "that's",
            'there is': "there's",
            'what is': "what's",
            'who is': "who's",
            'they are': "they're",
            'we are': "we're",
            'you are': "you're",
        }

    def humanize(self, text: str, intensity: str = 'medium', track_changes: bool = False) -> str:
        """
        Humanize the given text

        Args:
            text: Input text to humanize
            intensity: 'low', 'medium', or 'high' - determines how much to modify
            track_changes: Whether to track changes made

        Returns:
            Humanized text
        """
        if track_changes:
            result, changes = self.humanize_with_tracking(text, intensity)
            return result

        if not text or len(text.strip()) == 0:
            return text

        # Split into sentences for processing
        sentences = self._split_into_sentences(text)

        # Apply humanization based on intensity
        humanized_sentences = []

        for i, sentence in enumerate(sentences):
            # Apply different techniques based on intensity
            processed = sentence

            # Rule-based humanization (always applied)
            processed = self._apply_word_replacements(processed, intensity, track=False)
            processed = self._add_contractions(processed, intensity, track=False)
            processed = self._vary_sentence_structure(processed, intensity)

            # Add transitions between sentences
            if i > 0 and random.random() < self._get_transition_probability(intensity):
                processed = self._add_transition(processed, i, sentences)

            # Model-based paraphrasing (if available and intensity is medium/high)
            if self.use_model and intensity in ['medium', 'high'] and len(sentence.split()) > 5:
                if random.random() < 0.3:  # Paraphrase 30% of sentences
                    paraphrased = self._paraphrase_sentence(processed)
                    if paraphrased:
                        processed = paraphrased

            humanized_sentences.append(processed)

        # Join sentences back together
        result = ' '.join(humanized_sentences)

        # Final cleanup
        result = self._cleanup_text(result)

        return result

    def humanize_with_tracking(self, text: str, intensity: str = 'medium') -> Tuple[str, List[Dict]]:
        """
        Humanize text and track all changes made

        Args:
            text: Input text to humanize
            intensity: 'low', 'medium', or 'high'

        Returns:
            Tuple of (humanized_text, changes_list)
        """
        self.changes = []  # Reset changes

        if not text or len(text.strip()) == 0:
            return text, []

        # Split into sentences for processing
        sentences = self._split_into_sentences(text)

        # Apply humanization based on intensity
        humanized_sentences = []

        for i, sentence in enumerate(sentences):
            # Apply different techniques based on intensity
            processed = sentence

            # Rule-based humanization (always applied)
            processed = self._apply_word_replacements(processed, intensity, track=True)
            processed = self._add_contractions(processed, intensity, track=True)
            processed = self._vary_sentence_structure(processed, intensity)

            # Add transitions between sentences
            if i > 0 and random.random() < self._get_transition_probability(intensity):
                old_processed = processed
                processed = self._add_transition(processed, i, sentences)
                if old_processed != processed:
                    # Extract the transition word
                    transition = processed.split()[0]
                    self.changes.append({
                        'type': 'transition_added',
                        'original': old_processed,
                        'changed': processed,
                        'word': transition
                    })

            # Model-based paraphrasing (if available and intensity is medium/high)
            if self.use_model and intensity in ['medium', 'high'] and len(sentence.split()) > 5:
                if random.random() < 0.3:  # Paraphrase 30% of sentences
                    paraphrased = self._paraphrase_sentence(processed)
                    if paraphrased:
                        self.changes.append({
                            'type': 'paraphrased',
                            'original': processed,
                            'changed': paraphrased
                        })
                        processed = paraphrased

            humanized_sentences.append(processed)

        # Join sentences back together
        result = ' '.join(humanized_sentences)

        # Final cleanup
        result = self._cleanup_text(result)

        return result, self.changes

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _apply_word_replacements(self, sentence: str, intensity: str, track: bool = False) -> str:
        """Replace formal words with more casual alternatives"""
        probability = {
            'low': 0.2,
            'medium': 0.4,
            'high': 0.6
        }.get(intensity, 0.4)

        words = sentence.split()
        result = []

        for word in words:
            word_lower = word.lower().strip('.,!?;:')
            if word_lower in self.word_replacements and random.random() < probability:
                replacement = random.choice(self.word_replacements[word_lower])
                # Preserve capitalization
                if word[0].isupper():
                    replacement = replacement.capitalize()
                # Preserve punctuation
                punctuation = ''.join([c for c in word if c in '.,!?;:'])

                if track:
                    self.changes.append({
                        'type': 'word_replacement',
                        'original': word_lower,
                        'changed': replacement,
                        'position': len(result)
                    })

                result.append(replacement + punctuation)
            else:
                result.append(word)

        return ' '.join(result)

    def _add_contractions(self, sentence: str, intensity: str, track: bool = False) -> str:
        """Add contractions for more natural flow"""
        probability = {
            'low': 0.3,
            'medium': 0.5,
            'high': 0.7
        }.get(intensity, 0.5)

        if random.random() > probability:
            return sentence

        result = sentence
        for phrase, contraction in self.contractions.items():
            if phrase in result.lower():
                # Case-insensitive replacement
                pattern = re.compile(re.escape(phrase), re.IGNORECASE)
                new_result = pattern.sub(contraction, result, count=1)

                if track and new_result != result:
                    self.changes.append({
                        'type': 'contraction',
                        'original': phrase,
                        'changed': contraction
                    })

                result = new_result
                break  # Only one contraction per sentence

        return result

    def _vary_sentence_structure(self, sentence: str, intensity: str) -> str:
        """Add variety to sentence structure"""
        if intensity == 'low' or random.random() < 0.7:
            return sentence

        # Occasionally add a sentence starter
        if random.random() < 0.2 and len(sentence.split()) > 8:
            starter = random.choice(self.sentence_starters)
            # Make the original sentence lowercase after the starter
            sentence = sentence[0].lower() + sentence[1:]
            return f"{starter} {sentence}"

        return sentence

    def _add_transition(self, sentence: str, position: int, all_sentences: List[str]) -> str:
        """Add transition words between sentences"""
        # Determine transition type based on context
        transition_types = list(self.transitions.keys())
        transition_type = random.choice(transition_types)
        transition = random.choice(self.transitions[transition_type])

        return f"{transition} {sentence[0].lower()}{sentence[1:]}"

    def _get_transition_probability(self, intensity: str) -> float:
        """Get probability of adding transitions"""
        return {
            'low': 0.1,
            'medium': 0.2,
            'high': 0.3
        }.get(intensity, 0.2)

    def _paraphrase_sentence(self, sentence: str) -> str:
        """Use T5 model to paraphrase a sentence"""
        if not self.use_model or self.model is None:
            return None

        try:
            # Prepare input for T5
            input_text = f"paraphrase: {sentence}"
            inputs = self.tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)

            # Generate paraphrase
            outputs = self.model.generate(
                inputs,
                max_length=512,
                num_beams=4,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
            )

            paraphrased = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Only return if it's different and reasonable
            if paraphrased and paraphrased != sentence and len(paraphrased) > 10:
                return paraphrased

        except Exception as e:
            logger.debug(f"Paraphrasing error: {e}")

        return None

    def _cleanup_text(self, text: str) -> str:
        """Final cleanup of the text"""
        # Fix double spaces
        text = re.sub(r'\s+', ' ', text)

        # Fix spaces before punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)

        # Ensure space after punctuation
        text = re.sub(r'([.,!?;:])([A-Za-z])', r'\1 \2', text)

        # Fix double punctuation
        text = re.sub(r'([.,!?])\1+', r'\1', text)

        return text.strip()


# Standalone function for quick usage
def humanize_text(text: str, intensity: str = 'medium', use_model: bool = True) -> str:
    """
    Quick function to humanize text without creating a TextHumanizer instance

    Args:
        text: Text to humanize
        intensity: 'low', 'medium', or 'high'
        use_model: Whether to use transformer model

    Returns:
        Humanized text
    """
    humanizer = TextHumanizer(use_model=use_model)
    return humanizer.humanize(text, intensity=intensity)
