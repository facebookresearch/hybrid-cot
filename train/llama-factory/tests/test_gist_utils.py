import pytest
import torch
from transformers import AutoTokenizer

from llamafactory.train.gist_sft.utils import (
    create_gist_position_ids_v1_impl1,
    create_gist_position_ids_v1_impl2,
    get_gist_tokens,
)


@pytest.fixture
def setup_tokenizer():
    """Set up Qwen2.5 tokenizer with gist tokens and pad token."""
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = "<|fim_pad|>"
    
    # Add gist tokens
    gist_tokens = get_gist_tokens(num_tokens=9, gist_token_base="<|gist-{i}|>")
    tokenizer.add_tokens(gist_tokens)
    tokenizer.add_tokens(["<gist>", "</gist>"])
    gist_token_ids = [tokenizer.convert_tokens_to_ids(token) for token in gist_tokens]
    
    return tokenizer, gist_token_ids


class TestGistPositionIds:
    """Test suite for gist position ID creation functions."""
    
    def test_simple_no_gist_tokens(self, setup_tokenizer):
        """Test both implementations with no gist tokens (should be identical to arange)."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        # Simple sequence without gist tokens
        text = "Hello world this is a test"
        input_ids = tokenizer.encode(text, return_tensors="pt")
        
        result1 = create_gist_position_ids_v1_impl1(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=1,
            input_context_positions=[0],
        )
        
        result2 = create_gist_position_ids_v1_impl2(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=1,
            input_context_positions=[0],
        )
        
        expected = torch.arange(input_ids.shape[1]).unsqueeze(0)
        
        assert torch.equal(result1, expected), f"impl1 failed: {result1} != {expected}"
        assert torch.equal(result2, expected), f"impl2 failed: {result2} != {expected}"
        assert torch.equal(result1, result2), f"Implementations differ: {result1} != {result2}"
    
    def test_simple_with_gist_tokens(self, setup_tokenizer):
        """Test both implementations with simple manually constructed input."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        # Create a simple sequence: [normal tokens] + [gist token] + [normal tokens]
        normal_tokens = tokenizer.encode("Hello world", add_special_tokens=False)
        gist_token_id = gist_token_ids[0]  # First gist token
        more_normal_tokens = tokenizer.encode("test end", add_special_tokens=False)
        
        # Construct: normal_tokens + gist_token + more_normal_tokens
        input_sequence = normal_tokens + [gist_token_id] + more_normal_tokens
        input_ids = torch.tensor([input_sequence])
        
        result1 = create_gist_position_ids_v1_impl1(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=1,
            input_context_positions=[0],
        )
        
        result2 = create_gist_position_ids_v1_impl2(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input", 
            gist_size=1,
            input_context_positions=[0],
        )
        
        # Both implementations should produce the same result
        assert torch.equal(result1, result2), f"Implementations differ: {result1} != {result2}"
        
        # Verify the position IDs make sense
        assert result1.shape == input_ids.shape, f"Shape mismatch: {result1.shape} != {input_ids.shape}"

    def test_simple_examples_with_gist_tokens(self, setup_tokenizer):
        """Test both implementations with simple manually constructed input."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        examples = [
            "Hello world <gist><|gist-1|></gist> test end",
            "<|fim_pad|>Hello world <gist><|gist-1|></gist> test end",
            "<|fim_pad|>Hello world <gist><|gist-1|></gist> test end<|gist-2|>asd",
            "Hello world <gist><|gist-1|></gist> test end<|fim_pad|>",
        ]
        results = [
            [0, 1, 2, 3, 2, 3, 4, 5],
            [0, 0, 1, 2, 3, 2, 3, 4, 5],
            [0, 0, 1, 2, 3, 2, 3, 4, 5, 3, 4],
            [0, 1, 2, 3, 2, 3, 4, 5, 0],
        ]
        for example, result in zip(examples, results):
            input_ids = tokenizer.encode(example, return_tensors="pt", add_special_tokens=False)
        
            result1 = create_gist_position_ids_v1_impl1(
                context=input_ids,
                gist_token_ids=gist_token_ids,
                attention_pattern="cross_gist+input",
                gist_size=1,
                input_context_positions=[2],
                pad_token=tokenizer.pad_token_id,
            )
            
            result2 = create_gist_position_ids_v1_impl2(
                context=input_ids,
                gist_token_ids=gist_token_ids,
                attention_pattern="cross_gist+input", 
                gist_size=1,
                input_context_positions=[2],
                pad_token=tokenizer.pad_token_id,
            )
            result = torch.tensor([result])
            assert torch.allclose(result1, result), f"Implementations differ: {result1} != {result}"
            assert torch.allclose(result2, result), f"Implementations differ: {result2} != {result}"
    
    def test_padding_handling(self, setup_tokenizer):
        """Test both implementations handle padding correctly."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        # Create sequence with left padding
        normal_tokens = tokenizer.encode("Hello world", add_special_tokens=False)
        pad_token_id = tokenizer.pad_token_id
        
        # Add padding at the beginning
        padded_sequence = [pad_token_id, pad_token_id] + normal_tokens
        input_ids = torch.tensor([padded_sequence])
        
        result1 = create_gist_position_ids_v1_impl1(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=1,
            input_context_positions=[0],
            pad_token=pad_token_id,
        )
        
        result2 = create_gist_position_ids_v1_impl2(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=1,
            input_context_positions=[0],
            pad_token=pad_token_id,
        )
        
        # Padding positions should be 0
        assert result1[0, :2].equal(torch.zeros(2)), f"Padding positions not zero in impl1: {result1[0, :2]}"
        assert result2[0, :2].equal(torch.zeros(2)), f"Padding positions not zero in impl2: {result2[0, :2]}"
        assert torch.equal(result1, result2), f"Implementations differ: {result1} != {result2}"
    
    def test_exemplar_gist_continuation(self, setup_tokenizer):
        """Test with the provided exemplar gist continuation example."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        example = """<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user
Let $ABC$ be a triangle inscribed in circle $\\omega$. Let the tangents to $\\omega$ at $B$ and $C$ intersect at point $D$, and let $\\overline{AD}$ intersect $\\omega$ at $P$. If $AB=5$, $BC=9$, and $AC=10$, $AP$ can be written as the form $\\frac{m}{n}$, where $m$ and $n$ are relatively prime integers. Find $m + n$.\n[asy] import olympiad;  unitsize(15);  pair A, B, C, D, E, F, P, O;  C = origin; A = (10,0); B = (7.8, 4.4899); draw(A--B--C--cycle); draw(A..B..C..cycle, red+dotted);  O = circumcenter(A, B, C);  E = rotate(90,B) * (O); F = rotate(90,C) * (O);  D = IP(B..E + (B-E)*4, C..F + (C-F)*-3);  draw(B--D--C--D--A);  P = IP(D..A, A..B..C);  dot(A); dot(B); dot(C); dot(D); dot(P); label("$A$", A, dir(335)); label("$B$", B, dir(65)); label("$C$", C, dir(200)); label("$D$", D, dir(135)); label("$P$", P, dir(235)); [/asy].<|im_end|>
<|im_start|>assistant
<gist><|gist-1|><|gist-2|><|gist-3|><|gist-4|><|gist-5|><|gist-6|><|gist-7|><|gist-8|><|gist-9|></gist><think> Okay, so I have this geometry problem here about triangle ABC inscribed in a circle ω. The tangents at B and C meet at point D, then AD intersects ω again at P. We need to find AP expressed as m/n and then compute m + n. Hmm, okay, let's start breaking this down step by step.<gist><|gist-1|><|gist-2|><|gist-3|><|gist-4|><|gist-5|><|gist-6|><|gist-7|><|gist-8|>"""
        
        # Tokenize the example
        input_ids = tokenizer.encode(example, return_tensors="pt")
        
        result1 = create_gist_position_ids_v1_impl1(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=9,  # 9 gist tokens per block
            input_context_positions=[0],
        )
        
        result2 = create_gist_position_ids_v1_impl2(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=9,
            input_context_positions=[0],
        )
        
        # Implementations should produce same result
        assert torch.equal(result1, result2), f"Implementations differ on exemplar: {result1} != {result2}"
        assert result1.shape == input_ids.shape, f"Shape mismatch: {result1.shape} != {input_ids.shape}"
    
    def test_exemplar_with_padding(self, setup_tokenizer):
        """Test with the provided exemplar with padding example."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        example = """<|fim_pad|><|fim_pad|><|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user
Let $ABC$ be a triangle inscribed in circle $\\omega$. Let the tangents to $\\omega$ at $B$ and $C$ intersect at point $D$, and let $\\overline{AD}$ intersect $\\omega$ at $P$. If $AB=5$, $BC=9$, and $AC=10$, $AP$ can be written as the form $\\frac{m}{n}$, where $m$ and $n$ are relatively prime integers. Find $m + n$.\n[asy] import olympiad;  unitsize(15);  pair A, B, C, D, E, F, P, O;  C = origin; A = (10,0); B = (7.8, 4.4899); draw(A--B--C--cycle); draw(A..B..C..cycle, red+dotted);  O = circumcenter(A, B, C);  E = rotate(90,B) * (O); F = rotate(90,C) * (O);  D = IP(B..E + (B-E)*4, C..F + (C-F)*-3);  draw(B--D--C--D--A);  P = IP(D..A, A..B..C);  dot(A); dot(B); dot(C); dot(D); dot(P); label("$A$", A, dir(335)); label("$B$", B, dir(65)); label("$C$", C, dir(200)); label("$D$", D, dir(135)); label("$P$", P, dir(235)); [/asy].<|im_end|>
<|im_start|>assistant
<gist><|gist-1|><|gist-2|><|gist-3|><|gist-4|><|gist-5|><|gist-6|><|gist-7|><|gist-8|><|gist-9|></gist><think> Okay, so I have this geometry problem here about triangle ABC inscribed in a circle ω. The tangents at B and C meet at point D, then AD intersects ω again at P. We need to find AP expressed as m/n and then compute m + n. Hmm, okay, let's start breaking this down step by step.<gist><|gist-1|><|gist-2|><|gist-3|><|gist-4|><|gist-5|><|gist-6|><|gist-7|><|gist-8|>"""
        
        # Tokenize the example
        input_ids = tokenizer.encode(example, return_tensors="pt")
        
        result1 = create_gist_position_ids_v1_impl1(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=9,
            input_context_positions=[0],
            pad_token=tokenizer.pad_token_id,
        )
        
        result2 = create_gist_position_ids_v1_impl2(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=9,
            input_context_positions=[0],
            pad_token=tokenizer.pad_token_id,
        )
        
        # Implementations should produce same result
        assert torch.equal(result1, result2), f"Implementations differ on padded exemplar: {result1} != {result2}"
        
        # Check that padding positions are 0
        pad_positions = (input_ids[0] == tokenizer.pad_token_id).nonzero().squeeze(-1)
        if len(pad_positions) > 0:
            assert result1[0, pad_positions].equal(torch.zeros(len(pad_positions))), "Padding positions not zero in impl1"
            assert result2[0, pad_positions].equal(torch.zeros(len(pad_positions))), "Padding positions not zero in impl2"
    
    def test_different_attention_patterns(self, setup_tokenizer):
        """Test both implementations with different attention patterns."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        # Simple sequence with gist tokens
        normal_tokens = tokenizer.encode("Hello world", add_special_tokens=False)
        gist_tokens = gist_token_ids[:3]  # Use first 3 gist tokens
        more_normal_tokens = tokenizer.encode("test end", add_special_tokens=False)
        
        input_sequence = normal_tokens + gist_tokens + more_normal_tokens
        input_ids = torch.tensor([input_sequence])
        
        patterns = ["cross_gist+input", "cross_gist+sink", "cross_gist"]
        
        for pattern in patterns:
            input_context_positions = [5] if "+input" in pattern else None
            
            result1 = create_gist_position_ids_v1_impl1(
                context=input_ids,
                gist_token_ids=gist_token_ids,
                attention_pattern=pattern,
                gist_size=3,
                input_context_positions=input_context_positions,
            )
            
            result2 = create_gist_position_ids_v1_impl2(
                context=input_ids,
                gist_token_ids=gist_token_ids,
                attention_pattern=pattern,
                gist_size=3,
                input_context_positions=input_context_positions,
            )
            
            assert torch.equal(result1, result2), f"Implementations differ for pattern {pattern}: {result1} != {result2}"
    
    def test_multiple_gist_blocks(self, setup_tokenizer):
        """Test both implementations with multiple gist blocks."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        # Create sequence with multiple gist blocks
        tokens1 = tokenizer.encode("First part", add_special_tokens=False)
        gist_block1 = gist_token_ids[:2]  # First 2 gist tokens
        tokens2 = tokenizer.encode("Middle part", add_special_tokens=False)
        gist_block2 = gist_token_ids[2:4]  # Next 2 gist tokens
        tokens3 = tokenizer.encode("Last part", add_special_tokens=False)
        
        input_sequence = tokens1 + gist_block1 + tokens2 + gist_block2 + tokens3
        input_ids = torch.tensor([input_sequence])
        
        result1 = create_gist_position_ids_v1_impl1(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=2,
            input_context_positions=[0],
        )
        
        result2 = create_gist_position_ids_v1_impl2(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=2,
            input_context_positions=[0],
        )
        
        assert torch.equal(result1, result2), f"Implementations differ on multiple blocks: {result1} != {result2}"
    
    def test_batch_processing(self, setup_tokenizer):
        """Test both implementations handle batches correctly."""
        tokenizer, gist_token_ids = setup_tokenizer
        
        # Create different sequences for batch
        seq1_tokens = tokenizer.encode("First sequence", add_special_tokens=False)
        seq2_tokens = tokenizer.encode("Second sequence longer", add_special_tokens=False)
        
        gist_token = gist_token_ids[0]
        
        seq1 = seq1_tokens + [gist_token] + seq1_tokens
        seq2 = seq2_tokens + [gist_token] + seq2_tokens
        
        # Pad to same length
        max_len = max(len(seq1), len(seq2))
        pad_token_id = tokenizer.pad_token_id
        
        seq1_padded = [pad_token_id] * (max_len - len(seq1)) + seq1
        seq2_padded = [pad_token_id] * (max_len - len(seq2)) + seq2
        
        input_ids = torch.tensor([seq1_padded, seq2_padded])
        
        result1 = create_gist_position_ids_v1_impl1(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=1,
            input_context_positions=[0, 0],
            pad_token=pad_token_id,
        )
        
        result2 = create_gist_position_ids_v1_impl2(
            context=input_ids,
            gist_token_ids=gist_token_ids,
            attention_pattern="cross_gist+input",
            gist_size=1,
            input_context_positions=[0, 0],
            pad_token=pad_token_id,
        )
        
        assert torch.equal(result1, result2), f"Implementations differ on batch: {result1} != {result2}"
        assert result1.shape == input_ids.shape, f"Shape mismatch: {result1.shape} != {input_ids.shape}"


if __name__ == "__main__":
    pytest.main([__file__]) 