from django.db import models

class KaggleRecord(models.Model):
    name = models.CharField(max_length=255)
    value = models.FloatField()
    timestamp = models.DateTimeField()

    def __str__(self):
        return f"{self.name} @ {self.timestamp}"
