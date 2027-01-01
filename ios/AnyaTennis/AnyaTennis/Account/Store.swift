// Store.swift
//
// Premium through the App Store, with StoreKit 2 and no billing vendor:
//
//   * two auto-renewing subscriptions in the group "Anya Premium",
//     anya.premium.annual and anya.premium.monthly, each with a 2-week free
//     introductory offer (Apple gives it once per Apple ID);
//   * a purchase carries the account's appAccountToken (from getEntitlement),
//     which ties the App Store transaction to the Anya account server-side;
//   * every verified transaction -- a purchase, a renewal or refund arriving
//     on Transaction.updates, one restored by AppStore.sync -- goes to the
//     verifyAppleTransaction function, which checks it against Apple and
//     grants or ends Premium. A transaction is finished only once the server
//     has it, so one made offline is delivered again at the next launch;
//   * Restore Purchases (guideline 3.1.2) = AppStore.sync, then re-send.
//
// Products.storekit (scheme Run option, and the tests) has the same products
// for local testing with no App Store Connect.
import StoreKit

@MainActor
final class Store: ObservableObject {
    static let annualID = "anya.premium.annual"
    static let monthlyID = "anya.premium.monthly"
    static let productIDs = [annualID, monthlyID]

    @Published private(set) var products: [Product] = []
    /// The Apple ID can still take the free trial.
    @Published private(set) var introEligible = false
    @Published private(set) var loadError: String?
    /// A transaction the server refused or couldn't take (shown on the paywall).
    @Published var message: String?

    /// Hands a transaction's JWS to the server (verifyAppleTransaction, then
    /// a token refresh). Throws if the server didn't take it.
    var deliver: ((String) async throws -> Void)?
    /// Whether anyone is signed in to hand transactions to.
    var canDeliver: () -> Bool = { false }

    private var updates: Task<Void, Never>?

    func start() {
        guard updates == nil else { return }
        updates = Task { [weak self] in
            for await result in Transaction.updates {
                guard let self else { return }
                do { try await self.handle(result) } catch {
                    self.message = error.localizedDescription
                    #if DEBUG
                    print("[store] update not delivered: \(error)")
                    #endif
                }
            }
        }
        Task { await loadProducts() }
    }

    func loadProducts() async {
        do {
            let loaded = try await Product.products(for: Self.productIDs)
            products = Self.productIDs.compactMap { id in loaded.first { $0.id == id } }
            introEligible = await products.first?.subscription?.isEligibleForIntroOffer ?? false
            loadError = products.isEmpty ? "The App Store has no Premium plans to show right now." : nil
        } catch {
            loadError = "Couldn't reach the App Store. \(error.localizedDescription)"
        }
    }

    /// Buy `product` for the account whose appAccountToken this is. Returns
    /// false if the user cancelled.
    func purchase(_ product: Product, appAccountToken: UUID) async throws -> Bool {
        let result = try await product.purchase(options: [.appAccountToken(appAccountToken)])
        switch result {
        case .success(let verification):
            try await handle(verification)
            introEligible = false
            return true
        case .pending:
            throw AccountError.purchasePending
        case .userCancelled:
            return false
        @unknown default:
            return false
        }
    }

    /// Restore Purchases: sync with the App Store, then hand the server every
    /// current Premium transaction.
    func restore() async throws {
        try await AppStore.sync()
        try await sendCurrentEntitlements()
    }

    /// The subscriptions this Apple ID holds now, to the server (after sign-in,
    /// so a reinstall or a new account picks them up).
    func sendCurrentEntitlements() async throws {
        var lastError: Error?
        for await result in Transaction.currentEntitlements {
            guard Self.productIDs.contains(result.unsafePayloadValue.productID) else { continue }
            do { try await handle(result) } catch { lastError = error }
        }
        if let lastError { throw lastError }
    }

    private func handle(_ result: VerificationResult<Transaction>) async throws {
        guard case .verified(let transaction) = result else { throw AccountError.unverifiedTransaction }
        guard Self.productIDs.contains(transaction.productID) else { return }
        // Nobody signed in: leave it unfinished; it comes back next launch.
        guard canDeliver(), let deliver else { throw AccountError.signInRequired }
        do {
            try await deliver(result.jwsRepresentation)
        } catch AccountError.belongsToAnotherAccount(let email) {
            // Settled: the server knows whose it is. Don't redeliver forever.
            await transaction.finish()
            throw AccountError.belongsToAnotherAccount(maskedEmail: email)
        }
        await transaction.finish()
    }

    // ── for the paywall ───────────────────────────────────────────────────

    /// "$39.99/year"
    static func priceLine(_ product: Product) -> String {
        guard let period = product.subscription?.subscriptionPeriod else { return product.displayPrice }
        return "\(product.displayPrice)/\(unit(period, plural: false))"
    }

    /// "14 days" for P2W, "1 month" for P1M.
    static func periodText(_ period: Product.SubscriptionPeriod) -> String {
        if period.unit == .week { return "\(period.value * 7) days" }
        return "\(period.value) \(unit(period, plural: period.value != 1))"
    }

    private static func unit(_ period: Product.SubscriptionPeriod, plural: Bool) -> String {
        let name: String
        switch period.unit {
        case .day: name = "day"
        case .week: name = "week"
        case .month: name = "month"
        case .year: name = "year"
        @unknown default: name = "period"
        }
        if !plural && period.value != 1 { return "\(period.value) \(name)s" }
        return plural ? name + "s" : name
    }

    /// The free trial's length, if this product has one: "14 days".
    static func trialText(_ product: Product) -> String? {
        guard let offer = product.subscription?.introductoryOffer, offer.paymentMode == .freeTrial else { return nil }
        return periodText(offer.period)
    }
}
