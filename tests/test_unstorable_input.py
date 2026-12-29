"""Input that PostgreSQL jsonb cannot store must be rejected with 400, never a 500."""

import pytest
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient

from flowforge.processing.models import ProcessingJob
from flowforge.workflows.models import WorkflowDefinition

pytestmark = pytest.mark.django_db


@pytest.fixture
def client():
    api_client = APIClient(raise_request_exception=False)
    api_client.force_authenticate(User.objects.create_user("unstorable", password="pw"))
    return api_client


def _upload(client, name, body):
    return client.post(
        "/api/v1/jobs/", {"file": SimpleUploadedFile(name, body)}, format="multipart"
    )


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("nan.json", b'[{"a": NaN}]'),
        ("infinity.json", b'[{"a": -Infinity}]'),
        ("overflow.json", b'[{"a": 1}, {"a": 1e999}]'),
        ("null-char.json", b'[{"a": "x\\u0000y"}]'),
        ("surrogate.json", b'[{"a": "\\ud800"}]'),
        ("null-char-key.json", b'[{"a\\u0000": 1}]'),
        ("surrogate-key-nested.json", b'[{"\\ud800": [1]}]'),
        ("null-char.csv", b"a,b\nx\x00y,2\n"),
        ("null-char-header.csv", b"a\x00,b\n1,2\n"),
    ],
)
def test_upload_rejects_unstorable_values(client, name, body):
    response = _upload(client, name, body)

    assert response.status_code == 400
    assert response.json()["detail"]
    assert not ProcessingJob.objects.exists()


def test_upload_error_names_the_record(client):
    response = _upload(client, "overflow.json", b'[{"a": 1}, {"a": 1e999}]')

    assert "index 1" in response.json()["detail"]


def test_upload_keeps_valid_unicode_and_large_integers(client):
    body = '[{"a": "नमस्ते \\ud83d\\ude00", "b": 12345678901234567890}]'.encode()

    response = _upload(client, "valid.json", body)

    assert response.status_code == 201
    assert ProcessingJob.objects.get().output_data == [{"a": "नमस्ते 😀", "b": 12345678901234567890}]


UNSTORABLE_STEPS = [
    '{"op": "filter_equals", "column": "a", "value": "\\u0000"}',
    '{"op": "filter_equals", "column": "a", "value": "\\ud800"}',
    '{"op": "filter_equals", "column": "a", "value": 1e999}',
    '{"op": "select_columns", "columns": ["a\\u0000"]}',
    '{"op": "rename_columns", "mapping": {"a\\u0000": "b"}}',
    '{"op": "\\ud800"}',
    '{"op": "filter_equals", "column": "a", "value": 1, "\\ud800": 1}',
]


@pytest.mark.parametrize("step", UNSTORABLE_STEPS)
def test_workflow_create_rejects_unstorable_steps(client, step):
    response = client.post(
        "/api/v1/workflows/",
        f'{{"name": "n", "steps": [{step}]}}',
        content_type="application/json",
    )

    assert response.status_code == 400
    assert not WorkflowDefinition.objects.exists()


@pytest.mark.parametrize("step", UNSTORABLE_STEPS)
def test_workflow_import_rejects_unstorable_steps(client, step):
    response = client.post(
        "/api/v1/workflows/import/",
        f'{{"format": "flowforge.workflow", "format_version": 1, "name": "n", "steps": [{step}]}}',
        content_type="application/json",
    )

    assert response.status_code == 400
    assert not WorkflowDefinition.objects.exists()


@pytest.mark.parametrize("step", UNSTORABLE_STEPS)
def test_workflow_patch_rejects_unstorable_steps(client, step):
    steps = [{"op": "select_columns", "columns": ["a"]}]
    created = client.post("/api/v1/workflows/", {"name": "n", "steps": steps}, format="json")

    response = client.patch(
        f"/api/v1/workflows/{created.json()['id']}/",
        f'{{"steps": [{step}]}}',
        content_type="application/json",
    )

    assert response.status_code == 400
    assert WorkflowDefinition.objects.get().steps == steps
