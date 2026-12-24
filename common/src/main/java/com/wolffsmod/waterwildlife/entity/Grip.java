package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.Cling;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import org.jetbrains.annotations.Nullable;

import net.minecraft.tags.BiomeTags;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.phys.Vec3;

/**
 * The hold that a sharksucker or a lamprey has on a larger animal. It is a passenger of that one, as a player is of a horse:
 * the clients then see it move without a jerk, it is saved with the other, and it costs less than swimming.
 */
public final class Grip
{
    private static final double TICKS_PER_SECOND = 20.0;
    /** An estimate, as is how long it stays: so long it swims by itself in between, in lengths of its stay. */
    private static final double PAUSE = 0.5;
    /** After a hold that failed or ended in fright, in ticks. */
    private static final int SHORT_PAUSE = 200;
    private static final int LOOK_INTERVAL = 20;
    /** No meal takes the other below this part of its health. Most fish survive a lamprey, and this one shall kill none. */
    private static final float SPARED = 0.5F;
    /** Its body stands off the flank by so many degrees, and the current lays it back. */
    private static final float SLANT = 25.0F;
    /** So far it lies on its side, because the sucker of a lamprey faces down. */
    private static final float ROLL = 75.0F;
    /** Where its sucker is, ahead of its middle and as a share of its length: on the head, or at the tip of the snout. */
    private static final double DISC_ON_HEAD = 0.34;
    private static final double DISC_AT_SNOUT = 0.49;

    private final WildFish fish;
    private final Cling cling;
    private int ticksLeft;
    private int untilNext;

    Grip(WildFish fish, Cling cling)
    {
        this.fish = fish;
        this.cling = cling;
    }

    public Cling cling()
    {
        return this.cling;
    }

    @Nullable
    public WildAnimal host()
    {
        return this.fish.getVehicle() instanceof WildAnimal host ? host : null;
    }

    /** Whether it would like to take hold of something now. */
    public boolean isFree()
    {
        // Lampreys come up the rivers to spawn and die, and eat nothing on their way.
        return host() == null && this.untilNext <= 0 && WildlifeConfig.animalsHoldOn() && !(this.cling.feeds() && this.fish.level().getBiome(this.fish.blockPosition()).is(BiomeTags.IS_RIVER));
    }

    /** Whether it could hold on to this one. */
    public boolean suits(WildAnimal other)
    {
        return this.cling.suits(this.fish.length(), other.biology(), other.length()) && other.isAlive() && other.isInWater() && !other.isCaught() && !other.isStunned()
        // Nothing feeds on the player's own fish.
            && (!this.cling.feeds() || other.isWild()) && hasPlaceFor(other, this.fish);
    }

    /** Whether nobody holds on there yet and the other can bear one more. */
    static boolean hasPlaceFor(WildAnimal host, WildFish guest)
    {
        return host.getPassengers().size() < WildlifeConfig.mostPerAnimal() && host.getPassengers().stream().noneMatch(other -> place(other) == place(guest));
    }

    /** Which of the places on another it takes. By its number, which server and clients both know. */
    private static int place(Entity guest)
    {
        return Math.floorMod(guest.getId(), Cling.PLACES);
    }

    /** To the right of the other, or with -1 to its left. */
    private static int side(int place)
    {
        return place == 1 ? -1 : 1;
    }

    /** By how many degrees it is drawn turned about its own length. */
    float roll()
    {
        return this.cling.feeds() && host() != null ? -ROLL * side(place(this.fish)) : 0.0F;
    }

    public boolean takeHold(WildAnimal host)
    {
        if (!suits(host) || !this.fish.startRiding(host))
        {
            this.untilNext = SHORT_PAUSE;
            return false;
        }
        this.fish.leaveShoal();
        this.fish.halt();
        this.ticksLeft = (int) (this.cling.seconds() * TICKS_PER_SECOND * (0.5 + this.fish.getRandom().nextDouble()));
        return true;
    }

    /** On the server, every tick. */
    void tick()
    {
        if (this.untilNext > 0)
            this.untilNext--;
        WildAnimal host = host();
        if (host == null)
            return;
        // Nothing is known of the hold of one that was loaded with the other, so that it ends.
        if (--this.ticksLeft <= 0)
            letGo((int) (PAUSE * this.cling.seconds() * TICKS_PER_SECOND), host);
        else if (this.fish.threat() != null || !host.isAlive() || host.isCaught() || !host.isInWater() || !WildlifeConfig.animalsHoldOn()
        // The other has come so close to the ground or a wall that there is no room for it.
            || this.fish.tickCount % LOOK_INTERVAL == 0 && !this.fish.level().noCollision(this.fish, this.fish.getBoundingBox().deflate(0.1 * this.fish.getBbHeight())))
            letGo(SHORT_PAUSE, null);
    }

    /** A meal counts when it is over, and only then. */
    private void letGo(int pause, @Nullable WildAnimal fedOn)
    {
        this.untilNext = pause;
        this.fish.stopRiding();
        if (fedOn == null || !this.cling.feeds())
            return;
        float left = fedOn.getHealth() - (float) WildlifeConfig.hostHarm();
        if (left >= SPARED * fedOn.getMaxHealth())
            fedOn.setHealth(left);
    }

    /** Where it wants to be, before it takes hold. */
    public Vec3 destination(WildAnimal host)
    {
        return spot(host).at;
    }

    /** Puts it in its place on the other, turned as that is. */
    void follow(Entity.MoveFunction move, WildAnimal host)
    {
        Spot spot = spot(host);
        this.fish.setYRot(spot.yaw);
        this.fish.setXRot(spot.pitch);
        this.fish.yBodyRot = spot.yaw;
        this.fish.yHeadRot = spot.yaw;
        move.accept(this.fish, spot.at.x, spot.at.y, spot.at.z);
    }

    private Spot spot(WildAnimal host)
    {
        int place = place(this.fish);
        double length = this.fish.lengthInBlocks();
        double halfWidth = 0.5 * host.biology().bodyWidth() * host.lengthInBlocks();
        float pitch = host.getXRot();
        if (this.cling.feeds())
        {
            // Behind the head and at either side, where the skin hardly moves.
            int side = side(place);
            Vec3 skin = point(host, host.getYRot(), pitch, (place == 2 ? -0.08 : 0.1) * host.bodyLength(), 0.92 * side * halfWidth, 0.45 * host.getBbHeight());
            float yaw = Mth.wrapDegrees(host.getYRot() - side * SLANT);
            return new Spot(skin.subtract(point(this.fish, yaw, pitch, DISC_AT_SNOUT * length, 0.0, this.cling.disc() * length).subtract(this.fish.position())), yaw, pitch);
        }
        // No further back, where the belly rises to the tail.
        double along = switch (place)
        {
            case 0 -> 0.16;
            case 1 -> 0.05;
            default -> 0.0;
        };
        double across = switch (place)
        {
            case 0 -> 0.0;
            case 1 -> 0.5;
            default -> -0.5;
        };
        // The wings of a ray hang below its belly and are no place to hold on to.
        boolean ray = host.biology().body() == BodyPlan.RAY;
        Vec3 skin = point(host, host.getYRot(), pitch, along * host.bodyLength(), (ray ? 0.4 * across : across) * halfWidth, (ray ? 0.28 : 0.03) * host.getBbHeight());
        return new Spot(skin.subtract(point(this.fish, host.getYRot(), pitch, DISC_ON_HEAD * length, 0.0, this.cling.disc() * length).subtract(this.fish.position())), host.getYRot(), pitch);
    }

    /** A point of an animal turned like this: so far ahead of its middle, to its right and above its lowest point, in blocks. It is drawn tilted about half its height. */
    private static Vec3 point(WildAnimal animal, float yaw, float pitch, double ahead, double right, double up)
    {
        double middle = 0.5 * animal.getBbHeight();
        Vec3 level = Vec3.directionFromRotation(0.0F, yaw);
        return animal.position().add(0.0, middle, 0.0).add(Vec3.directionFromRotation(pitch, yaw).scale(ahead)).add(new Vec3(-level.z, 0.0, level.x).scale(right))
            .add(Vec3.directionFromRotation(pitch - 90.0F, yaw).scale(up - middle));
    }

    private record Spot(Vec3 at, float yaw, float pitch)
    {}
}
