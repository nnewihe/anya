// The offline grace rules, ported from desktop/entitlement.py's evaluate().
import XCTest
@testable import AnyaTennis

final class GraceTests: XCTestCase {
    private let now = Date(timeIntervalSince1970: 1_800_000_000)
    private let day: TimeInterval = 86400

    private func claims(iatDaysAgo: Double = 1, entitled: Bool = true, expiresInDays: Double? = 30) -> TokenClaims {
        TokenClaims(uid: "u", iat: now.addingTimeInterval(-iatDaysAgo * day), entitled: entitled,
                    entExp: expiresInDays.map { now.addingTimeInterval($0 * day) }, plan: "a")
    }

    private func evaluate(_ claims: TokenClaims?, online: Bool = false, hwm: Date? = nil, uses: Int = 0) -> Grace.State {
        Grace.evaluate(claims: claims, now: now, online: online, highWaterMark: hwm ?? now.addingTimeInterval(-day),
                       offlineUses: uses)
    }

    func testNoTokenOrClaimIsUnentitled() {
        XCTAssertFalse(evaluate(nil).allowsReel)
        XCTAssertEqual(evaluate(claims(entitled: false)), .unentitled("no entitlement claim"))
        XCTAssertEqual(evaluate(claims(expiresInDays: nil)), .unentitled("no entitlement claim"))
    }

    func testOnlineAndCurrentIsEntitled() {
        XCTAssertEqual(evaluate(claims(), online: true), .entitled)
    }

    func testLapsedSubscriptionIsExpiredEvenOnline() {
        XCTAssertEqual(evaluate(claims(expiresInDays: -1), online: true), .expired("subscription lapsed"))
    }

    func testOfflineInsideGrace() {
        XCTAssertEqual(evaluate(claims(iatDaysAgo: 3)), .grace(daysLeft: 11))
    }

    func testOfflineGraceEndsFourteenDaysAfterIat() {
        XCTAssertTrue(evaluate(claims(iatDaysAgo: 13.9)).allowsReel)
        XCTAssertEqual(evaluate(claims(iatDaysAgo: 14)), .expired("grace window elapsed"))
    }

    func testEntExpBoundsGrace() {
        XCTAssertEqual(evaluate(claims(iatDaysAgo: 1, expiresInDays: -0.01)), .expired("subscription lapsed"))
    }

    func testClockRolledBack() {
        XCTAssertTrue(evaluate(claims(), hwm: now.addingTimeInterval(299)).allowsReel)
        XCTAssertEqual(evaluate(claims(), hwm: now.addingTimeInterval(301)), .expired("clock rolled back"))
    }

    func testOfflineUsesAreBounded() {
        XCTAssertTrue(evaluate(claims(), uses: Grace.maxOfflineUses - 1).allowsReel)
        XCTAssertEqual(evaluate(claims(), uses: Grace.maxOfflineUses), .expired("too many offline reels"))
    }

    func testDecodesAFirebaseShapedToken() {
        let payload: [String: Any] = ["user_id": "abc", "iat": 1_800_000_000, "ent": 1, "entExp": 1_900_000_000, "pl": "m"]
        let body = TokenClaims.base64URL(try! JSONSerialization.data(withJSONObject: payload))
        let parsed = TokenClaims(jwt: "eyJhbGciOiJSUzI1NiJ9.\(body).sig")
        XCTAssertEqual(parsed, TokenClaims(uid: "abc", iat: Date(timeIntervalSince1970: 1_800_000_000), entitled: true,
                                           entExp: Date(timeIntervalSince1970: 1_900_000_000), plan: "m"))
        XCTAssertNil(TokenClaims(jwt: "not a token"))
    }

    func testClaimResultParsing() {
        XCTAssertEqual(ClaimResult(json: ["ok": true, "unlimited": true]), .unlimited)
        XCTAssertEqual(ClaimResult(json: ["ok": true, "free": true, "nextFreeAt": 1_800_000_000]),
                       .free(nextFreeAt: Date(timeIntervalSince1970: 1_800_000_000)))
        XCTAssertEqual(ClaimResult(json: ["ok": true]), .already)
        XCTAssertEqual(ClaimResult(json: ["ok": false, "nextFreeAt": 1_800_000_000]),
                       .refused(nextFreeAt: Date(timeIntervalSince1970: 1_800_000_000)))
    }

    func testEntitlementParsing() {
        let info = EntitlementInfo(json: [
            "entitlement": ["active": true, "until": 1_900_000_000, "source": "apple"],
            "plan": "a", "source": "apple", "manageUrl": "https://apps.apple.com/account/subscriptions",
            "trialUsed": true, "freeMatch": ["available": false, "nextFreeAt": 1_800_000_000],
            "appAccountToken": "6F9619FF-8B86-D011-B42D-00C04FC964FF", "cancelAtPeriodEnd": false,
        ])
        XCTAssertTrue(info.active)
        XCTAssertEqual(info.source, .apple)
        XCTAssertEqual(info.plan, "a")
        XCTAssertTrue(info.trialUsed)
        XCTAssertFalse(info.freeMatchAvailable)
        XCTAssertEqual(info.nextFreeAt, Date(timeIntervalSince1970: 1_800_000_000))
        XCTAssertEqual(info.appAccountToken, UUID(uuidString: "6F9619FF-8B86-D011-B42D-00C04FC964FF"))
    }
}
