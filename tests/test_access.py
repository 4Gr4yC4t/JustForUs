import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import (
    AllowlistStore,
    AllowlistStoreError,
    authorize,
    parse_admin_command,
    parse_profile_command,
)


def make_store(path, seed_users=frozenset(), seed_chats=frozenset()):
    store = AllowlistStore(path)
    store.load(seed_users=seed_users, seed_chats=seed_chats)
    return store


class AuthorizeUnitTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "allowlist.json")

    def _authorize(self, **kwargs):
        store = kwargs.pop("store", None)
        if store is None:
            store = make_store(self.path, seed_users={100}, seed_chats={1})
        defaults = dict(
            user_id=200,
            chat_id=1,
            chat_type="group",
            operation="invoke_model",
            owner_id=None,
            require_user_and_chat=False,
        )
        defaults.update(kwargs)
        return authorize(store=store, **defaults)

    def test_user_allowlisted(self):
        decision = self._authorize(user_id=100, chat_id=999)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "user_allowlisted")

    def test_chat_allowlisted(self):
        decision = self._authorize(user_id=200, chat_id=1)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "chat_allowlisted")

    def test_neither_allowlisted_denied(self):
        decision = self._authorize(user_id=200, chat_id=999)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied_not_allowlisted")

    def test_empty_allowlist_denies(self):
        store = make_store(self.path)
        decision = self._authorize(user_id=100, chat_id=1, store=store)
        self.assertFalse(decision.allowed)

    def test_none_user_denied(self):
        decision = self._authorize(user_id=None, chat_id=1)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied_missing_identity")

    def test_owner_always_allowed(self):
        decision = self._authorize(user_id=200, owner_id=200)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "owner")

    def test_require_user_and_chat(self):
        store = make_store(self.path, seed_users={100}, seed_chats={1})

        # User allowed, chat not -> denied.
        decision = authorize(
            user_id=100, chat_id=999, chat_type="group", operation="invoke_model",
            owner_id=None, store=store, require_user_and_chat=True,
        )
        self.assertFalse(decision.allowed)

        # Both allowed -> allowed.
        decision = authorize(
            user_id=100, chat_id=1, chat_type="group", operation="invoke_model",
            owner_id=None, store=store, require_user_and_chat=True,
        )
        self.assertTrue(decision.allowed)

    def test_store_unavailable_fails_closed(self):
        store = make_store(self.path, seed_users={100})
        # Simulate an unavailable store by reloading a corrupt file.
        with open(self.path, "w") as fh:
            fh.write("not json")
        store.reload()
        self.assertFalse(store.available)

        decision = self._authorize(user_id=100, chat_id=1, store=store)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied_store_unavailable")

    def test_admin_owner_allowed(self):
        decision = authorize(
            user_id=200, chat_id=1, chat_type="group", operation="admin",
            owner_id=200, store=make_store(self.path),
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "owner")

    def test_admin_non_owner_denied(self):
        decision = authorize(
            user_id=100, chat_id=1, chat_type="group", operation="admin",
            owner_id=200, store=make_store(self.path),
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied_not_owner")

    def test_admin_without_owner_denied(self):
        decision = authorize(
            user_id=100, chat_id=1, chat_type="group", operation="admin",
            owner_id=None, store=make_store(self.path),
        )
        self.assertFalse(decision.allowed)


class AllowlistStoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "allowlist.json")

    def test_seed_on_missing_file(self):
        store = AllowlistStore(self.path)
        store.load(seed_users={100, 200}, seed_chats={-100})
        self.assertEqual(store.users, frozenset({100, 200}))
        self.assertEqual(store.chats, frozenset({-100}))
        self.assertTrue(os.path.exists(self.path))

    def test_existing_file_is_authoritative(self):
        with open(self.path, "w") as fh:
            fh.write('{"users": [1], "chats": [-100]}')
        store = AllowlistStore(self.path)
        store.load(seed_users={99})
        self.assertEqual(store.users, frozenset({1}))
        self.assertEqual(store.chats, frozenset({-100}))

    def test_add_and_remove_persist(self):
        store = AllowlistStore(self.path)
        store.load()
        store.add_user(100)
        store.add_chat(-100)
        store.remove_user(100)

        reloaded = AllowlistStore(self.path)
        reloaded.load()
        self.assertEqual(reloaded.users, frozenset())
        self.assertEqual(reloaded.chats, frozenset({-100}))

    def test_reload_picks_up_external_edits(self):
        store = AllowlistStore(self.path)
        store.load(seed_users={100})
        with open(self.path, "w") as fh:
            fh.write('{"users": [200], "chats": [-5]}')
        store.reload()
        self.assertEqual(store.users, frozenset({200}))
        self.assertEqual(store.chats, frozenset({-5}))

    def test_malformed_file_raises_and_fails_closed(self):
        with open(self.path, "w") as fh:
            fh.write("{not valid json")
        store = AllowlistStore(self.path)
        with self.assertRaises(AllowlistStoreError):
            store.load(seed_users={100})
        self.assertFalse(store.available)

    def test_malformed_file_reload_fails_closed(self):
        store = AllowlistStore(self.path)
        store.load(seed_users={100})
        with open(self.path, "w") as fh:
            fh.write("boom")
        store.reload()
        self.assertFalse(store.available)

    def test_missing_file_on_reload_clears(self):
        store = AllowlistStore(self.path)
        store.load(seed_users={100})
        os.remove(self.path)
        store.reload()
        self.assertTrue(store.available)
        self.assertEqual(store.users, frozenset())


class ParseAdminCommandTests(unittest.TestCase):
    def test_allow_user(self):
        cmd = parse_admin_command("/allow 123")
        self.assertEqual(cmd.action, "allow_user")
        self.assertEqual(cmd.target_id, 123)

    def test_allow_chat_negative(self):
        cmd = parse_admin_command("/allowchat -100123")
        self.assertEqual(cmd.action, "allow_chat")
        self.assertEqual(cmd.target_id, -100123)

    def test_deny_without_id(self):
        cmd = parse_admin_command("/deny")
        self.assertEqual(cmd.action, "deny_user")
        self.assertIsNone(cmd.target_id)

    def test_list_and_reload(self):
        self.assertEqual(parse_admin_command("/list").action, "list")
        self.assertEqual(parse_admin_command("/reload").action, "reload")

    def test_mention_filtering(self):
        self.assertIsNone(parse_admin_command("/allow@OtherBot 123", bot_username="MyBot"))
        cmd = parse_admin_command("/allow@MyBot 123", bot_username="MyBot")
        self.assertEqual(cmd.action, "allow_user")

    def test_not_a_command(self):
        self.assertIsNone(parse_admin_command("hello /allow please"))
        self.assertIsNone(parse_admin_command("/nc hello"))

    def test_ratelimit_on_off_status(self):
        self.assertEqual(parse_admin_command("/ratelimit on").action, "ratelimit_on")
        self.assertEqual(parse_admin_command("/ratelimit off").action, "ratelimit_off")
        self.assertEqual(parse_admin_command("/ratelimit").action, "ratelimit_status")
        self.assertEqual(
            parse_admin_command("/ratelimit status").action, "ratelimit_status"
        )

    def test_ratelimit_mention_filtering(self):
        self.assertIsNone(
            parse_admin_command("/ratelimit@OtherBot on", bot_username="MyBot")
        )
        cmd = parse_admin_command("/ratelimit@MyBot on", bot_username="MyBot")
        self.assertEqual(cmd.action, "ratelimit_on")

    def test_stats_command(self):
        self.assertEqual(parse_admin_command("/stats").action, "stats")
        self.assertEqual(parse_admin_command("/stats status").action, "stats")
        self.assertIsNone(parse_admin_command("/stats@OtherBot", bot_username="MyBot"))
        self.assertEqual(
            parse_admin_command("/stats@MyBot", bot_username="MyBot").action, "stats"
        )

    def test_profile_commands(self):
        self.assertEqual(parse_profile_command("/profile").action, "profile_show")
        self.assertEqual(parse_profile_command("/profile list").action, "profile_list")
        cmd = parse_profile_command("/profile set STRICT")
        self.assertEqual(cmd.action, "profile_set")
        self.assertEqual(cmd.profile_name, "STRICT")
        self.assertIsNone(cmd.chat_id)
        cmd = parse_profile_command("/profile set -100123 RELAXED")
        self.assertEqual(cmd.profile_name, "RELAXED")
        self.assertEqual(cmd.chat_id, -100123)
        self.assertIsNone(
            parse_profile_command("/profile@OtherBot list", bot_username="MyBot")
        )


if __name__ == "__main__":
    unittest.main()
