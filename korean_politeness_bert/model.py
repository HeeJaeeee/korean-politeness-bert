import torch
import torch.nn as nn
from transformers import BertModel

class BertHonorificTagger(nn.Module):
    def __init__(self, bert_model_name_or_path, num_labels, dropout_rate=0.2, config=None,
                 context_labels=0, speech_act_labels=0):
        super().__init__()
        self.num_labels = num_labels
        self.bert = (BertModel(config) if config is not None else
                     BertModel.from_pretrained(bert_model_name_or_path, local_files_only=True))
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.context_head = nn.Linear(hidden_size, context_labels) if context_labels else None
        self.speech_act_head = nn.Linear(hidden_size, speech_act_labels) if speech_act_labels else None
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )
        sequence_output = outputs.last_hidden_state  # (batch_size, seq_len, hidden_size)
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)  # (batch_size, seq_len, num_labels)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1))

        return {'loss': loss, 'logits': logits}

    def _sentence_features(self, input_ids, attention_mask=None, token_type_ids=None):
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids, return_dict=True).last_hidden_state
        return self.dropout(hidden[:, 0])

    def predict_context(self, input_ids, attention_mask=None, token_type_ids=None):
        return self.context_head(self._sentence_features(input_ids, attention_mask, token_type_ids))

    def predict_speech_act(self, input_ids, attention_mask=None, token_type_ids=None):
        return self.speech_act_head(self._sentence_features(input_ids, attention_mask, token_type_ids))
