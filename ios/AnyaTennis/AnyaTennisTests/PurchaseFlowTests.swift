// The whole Premium flow in the simulator, with no App Store Connect and no
// backend: Products.storekit through StoreKitTest, the server through
// StubBackend (the host app has no GoogleService-Info.plist in Debug).
import StoreKitTest
import XCTest
@testable import AnyaTennis

@MainActor
final class PurchaseFlowTests: XCTestCase {
    private var session: SKTestSession!

    override func setUp() async throws {
        session = try SKTestSession(configurationFileNamed: "Products")
        session.resetToDefaultState()
        session.disableDialogs = true
        session.clearTransactions()
        StubBackend.shared.reset()
        TokenCache.delete()
    }

    func testFreeMatchThenTrialPurchaseThenRestoreConflict() async throws {
        XCTAssertTrue(AccountConfig.usesStub)
        let auth = AuthService()
        let entitlements = EntitlementService(backend: StubBackend.shared, auth: auth)

        // Signed out: the reel asks for sign-in.
        var gate = await entitlements.authorizeReel(matchID: "m1")
        XCTAssertEqual(gate, .signIn)

        try await auth.signIn(email: "first@example.com", password: "secret1")
        await entitlements.refresh()
        XCTAssertEqual(entitlements.info?.freeMatchAvailable, true)
        XCTAssertEqual(entitlements.statusLine, "1 free match available")

        // The free match, idempotent per match; the next one is refused.
        gate = await entitlements.authorizeReel(matchID: "m1")
        XCTAssertEqual(gate, .allowed)
        gate = await entitlements.authorizeReel(matchID: "m1")
        XCTAssertEqual(gate, .allowed)
        gate = await entitlements.authorizeReel(matchID: "m2")
        guard case .premium(let next) = gate else { return XCTFail("expected premium, got \(gate)") }
        XCTAssertNotNil(next)
        await entitlements.refresh()
        XCTAssertTrue(entitlements.noFreeMatchLeft)

        // Products.storekit: two plans, both with a 2-week free trial.
        let store = Store()
        store.canDeliver = { true }
        store.deliver = { jws in
            try await StubBackend.shared.verifyAppleTransaction(jws: jws)
            await entitlements.refresh()
        }
        await store.loadProducts()
        XCTAssertEqual(store.products.map(\.id), [Store.annualID, Store.monthlyID])
        XCTAssertTrue(store.introEligible)
        let annual = try XCTUnwrap(store.products.first)
        XCTAssertEqual(Store.trialText(annual), "14 days")
        XCTAssertEqual(Store.priceLine(annual), "$39.99/year")
        XCTAssertEqual(Store.priceLine(store.products[1]), "$4.99/month")

        // Buy with the account's appAccountToken: the server grants Premium.
        let token = try XCTUnwrap(entitlements.info?.appAccountToken)
        let bought = try await store.purchase(annual, appAccountToken: token)
        XCTAssertTrue(bought)
        XCTAssertTrue(entitlements.isPremium)
        XCTAssertEqual(entitlements.info?.source, .apple)
        XCTAssertEqual(entitlements.info?.plan, "a")
        XCTAssertEqual(entitlements.info?.trialUsed, true)
        gate = await entitlements.authorizeReel(matchID: "m2")
        XCTAssertEqual(gate, .allowed)

        // The claim was cached: offline, Premium still gets reels (grace).
        XCTAssertTrue(entitlements.offlineGrace.allowsReel)
        UserDefaults.standard.set(true, forKey: "AnyaStubOffline")
        defer { UserDefaults.standard.removeObject(forKey: "AnyaStubOffline") }
        gate = await entitlements.authorizeReel(matchID: "m3")
        XCTAssertEqual(gate, .allowed)
        UserDefaults.standard.removeObject(forKey: "AnyaStubOffline")

        // Another Anya account on the same Apple ID: restore is refused.
        auth.signOut()
        entitlements.signedOut()
        try await auth.signIn(email: "second@example.com", password: "secret2")
        await entitlements.refresh()
        XCTAssertFalse(entitlements.isPremium)
        do {
            try await store.sendCurrentEntitlements()
            XCTFail("a subscription of another account was accepted")
        } catch AccountError.belongsToAnotherAccount(let email) {
            XCTAssertEqual(email, "f…@example.com")
        }

        // Offline and free: wait for the internet.
        UserDefaults.standard.set(true, forKey: "AnyaStubOffline")
        gate = await entitlements.authorizeReel(matchID: "m4")
        XCTAssertEqual(gate, .offline)
    }

    func testDeletingTheAccountReportsTheStoreSubscription() async throws {
        let auth = AuthService()
        let entitlements = EntitlementService(backend: StubBackend.shared, auth: auth)
        try await auth.signIn(email: "delete@example.com", password: "secret1")
        await entitlements.refresh()
        let store = Store()
        store.canDeliver = { true }
        store.deliver = { try await StubBackend.shared.verifyAppleTransaction(jws: $0) }
        await store.loadProducts()
        let monthly = try XCTUnwrap(store.products.first { $0.id == Store.monthlyID })
        _ = try await store.purchase(monthly, appAccountToken: try XCTUnwrap(entitlements.info?.appAccountToken))
        let left = try await StubBackend.shared.deleteAccount()
        XCTAssertEqual(left, .apple)
        XCTAssertNil(StubBackend.shared.currentUser)
    }
}
