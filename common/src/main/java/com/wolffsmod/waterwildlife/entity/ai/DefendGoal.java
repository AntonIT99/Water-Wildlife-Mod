package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Defence;
import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import org.jetbrains.annotations.Nullable;

import net.minecraft.sounds.SoundEvents;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Bites whoever hurts it, or follows it so closely that it cannot get away, once and then flees. Some warn first: a grey reef
 * shark arches its back when a diver rushes at it, most of all where it has no way out, and bites only one who still comes
 * closer. None of them ever looks for somebody to bite.
 */
public class DefendGoal extends Goal
{
    private static final int LOOK_INTERVAL = 10;
    private static final double SIGHT = 8.0;
    /** Faster than anyone swims without sprinting, in blocks per second. */
    private static final double RUSH = 3.0;
    /** A diver who rushes at it is a danger from here on, or already from farther away if there is no way out. */
    private static final double TOO_NEAR = 4.0;
    private static final double TOO_NEAR_WHEN_CRAMPED = 7.0;
    private static final int WAYS_OUT = 8;
    private static final double WAY_OUT = 4.0;
    /** With so many of the ways out blocked it is cramped. */
    private static final int CRAMPED = 4;
    /** So close to its body a follower has cornered it, and after so many ticks of that it defends itself. */
    private static final double CORNERED = 1.0;
    private static final int PATIENCE = 40;
    /** Time enough to see the warning and to back off. */
    private static final int SHORTEST_WARNING = 40;
    private static final int LONGEST_WARNING = 120;
    private static final double IGNORED = 2.0;
    private static final double HEEDED = 6.0;
    /** How far it strikes, in its own lengths and at most in blocks: sharks attacked a submersible from 6 m. */
    private static final double STRIKE_RANGE = 4.0;
    private static final double LONGEST_STRIKE_RANGE = 6.0;
    /** A blow pushes it away, and a moray needs more than a second to turn round and come back. */
    private static final int LONGEST_STRIKE = 60;
    /** What it takes a slow one, such as a sea snake, to turn round, before it swims back all the way. */
    private static final int TURN = 40;
    /** After a bite it only flees for a while, whatever happens. */
    private static final int PAUSE = 600;
    private static final int FRESH_WOUND = 5;

    private enum Phase
    {
        WARN, STRIKE, DONE
    }

    private final WildFish fish;
    private final boolean warns;
    private Phase phase = Phase.DONE;
    private int phaseTicks;
    private int calmUntil;
    private int warnedUntil;
    private int lastLook;
    private int pressed;
    private int answeredWound = -1;
    @Nullable
    private LivingEntity opponent;
    @Nullable
    private Player watched;
    private Vec3 watchedAt = Vec3.ZERO;
    /** Which way round it circles while it warns. */
    private int side = 1;

    public DefendGoal(WildFish fish)
    {
        this.fish = fish;
        this.warns = fish.biology().defence() == Defence.WARNS;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (!this.fish.isInWater() || this.fish.isCaught() || this.fish.tickCount < this.calmUntil)
            return false;
        if (isWounded())
        {
            this.phase = Phase.STRIKE;
            return true;
        }
        int elapsed = this.fish.tickCount - this.lastLook;
        if (elapsed < LOOK_INTERVAL)
            return false;
        this.lastLook = this.fish.tickCount;
        Player near = this.fish.level().getNearestPlayer(this.fish.getX(), this.fish.getY(), this.fish.getZ(), SIGHT, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        double speed = near != null && near == this.watched ? approach(near, elapsed) : 0.0;
        this.watched = near;
        if (near == null || !near.isInWater())
        {
            this.pressed = 0;
            return false;
        }
        this.watchedAt = near.position();
        this.pressed = this.fish.threat() != null && distance(near) < CORNERED ? this.pressed + elapsed : 0;
        this.opponent = near;
        if (this.pressed >= PATIENCE)
        {
            this.pressed = 0;
            this.phase = this.warns && this.fish.tickCount >= this.warnedUntil ? Phase.WARN : Phase.STRIKE;
            return this.phase == Phase.WARN || bites();
        }
        this.phase = Phase.WARN;
        // One in a tank is used to people who swim about.
        return this.warns && this.fish.tank() == null && this.fish.tickCount >= this.warnedUntil && speed > RUSH && distance(near) < TOO_NEAR_WHEN_CRAMPED && (distance(near) < TOO_NEAR || isCramped())
            && this.fish.hasLineOfSight(near);
    }

    /** Whether someone within its reach has just hurt it. Each wound is answered once at most. */
    private boolean isWounded()
    {
        LivingEntity attacker = this.fish.getLastHurtByMob();
        int wound = this.fish.getLastHurtByMobTimestamp();
        if (attacker == null || wound == this.answeredWound || this.fish.tickCount - wound > FRESH_WOUND)
            return false;
        this.answeredWound = wound;
        this.opponent = attacker;
        return bites() && isReachable(attacker);
    }

    private boolean bites()
    {
        return this.fish.mayHarm();
    }

    private boolean isReachable(LivingEntity other)
    {
        return other.isAlive() && other.canBeSeenAsEnemy() && other.isInWater() && distance(other) < Math.min(STRIKE_RANGE * this.fish.lengthInBlocks(), LONGEST_STRIKE_RANGE)
            && this.fish.hasLineOfSight(other);
    }

    /** How fast this player comes towards it, in blocks per second. The server knows only where players are, not how fast they swim. */
    private double approach(Player player, int elapsed)
    {
        Vec3 way = player.position().subtract(this.watchedAt);
        return way.dot(this.fish.position().subtract(player.position()).normalize()) * 20.0 / elapsed;
    }

    /** Between the two bodies. */
    private double distance(LivingEntity other)
    {
        Vec3 nearest = nearest(other, this.fish.getBoundingBox().getCenter());
        return Math.sqrt(this.fish.getBoundingBox().distanceToSqr(nearest));
    }

    private static Vec3 nearest(LivingEntity other, Vec3 to)
    {
        var box = other.getBoundingBox();
        return new Vec3(Mth.clamp(to.x, box.minX, box.maxX), Mth.clamp(to.y, box.minY, box.maxY), Mth.clamp(to.z, box.minZ, box.maxZ));
    }

    private boolean isCramped()
    {
        Vec3 from = this.fish.getBoundingBox().getCenter();
        int blocked = 0;
        for (int i = 0; i < WAYS_OUT; i++)
        {
            Vec3 to = from.add(Vec3.directionFromRotation(0.0F, i * 360.0F / WAYS_OUT).scale(WAY_OUT));
            if (this.fish.level().clip(new ClipContext(from, to, ClipContext.Block.COLLIDER, ClipContext.Fluid.NONE, this.fish)).getType() != HitResult.Type.MISS)
                blocked++;
        }
        return blocked >= CRAMPED;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.phase != Phase.DONE && this.opponent != null && this.opponent.isAlive() && this.opponent.canBeSeenAsEnemy() && this.fish.isInWater() && !this.fish.isCaught();
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.fish.getNavigation().stop();
        Phase first = this.phase;
        if (first == Phase.WARN)
        {
            this.phaseTicks = 0;
            this.side = this.fish.getRandom().nextBoolean() ? 1 : -1;
            this.fish.setPosture(Posture.THREATENING);
        }
        else
            strike();
    }

    @Override
    public void stop()
    {
        if (this.fish.posture() == Posture.THREATENING)
            this.fish.setPosture(Posture.FREE);
        this.fish.setMouthOpen(false);
        this.phase = Phase.DONE;
        this.opponent = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        LivingEntity other = this.opponent;
        if (other == null)
            return;
        this.phaseTicks++;
        if (this.phase == Phase.WARN)
            warn(other);
        else if (this.phase == Phase.STRIKE)
            strike(other);
    }

    private void warn(LivingEntity other)
    {
        // Hurt while it warns, it does not wait any longer.
        if (isWounded() || this.phaseTicks > SHORTEST_WARNING && distance(other) < IGNORED && bites() && isReachable(other))
        {
            strike();
            return;
        }
        if (this.phaseTicks > LONGEST_WARNING || this.phaseTicks > SHORTEST_WARNING && distance(other) > HEEDED)
        {
            leave(other, LONGEST_WARNING);
            return;
        }
        // Across the way of the other, so that its arched back is seen from the side, and slowly farther away.
        if (this.fish.horizontalCollision && this.phaseTicks % LOOK_INTERVAL == 0)
            this.side = -this.side;
        Vec3 away = this.fish.position().subtract(other.position()).multiply(1.0, 0.0, 1.0).normalize();
        Vec3 goal = this.fish.position().add(new Vec3(-away.z, 0.0, away.x).scale(2.0 * this.side)).add(away.scale(0.5));
        this.fish.getMoveControl().setWantedPosition(goal.x, goal.y, goal.z, 1.0);
    }

    private void strike()
    {
        this.phase = Phase.STRIKE;
        this.phaseTicks = 0;
        this.fish.setPosture(Posture.FREE);
        this.fish.setMouthOpen(true);
        if (this.opponent != null)
            this.fish.dash(nearest(this.opponent, this.fish.mouth()).subtract(this.fish.mouth()));
    }

    private void strike(LivingEntity other)
    {
        Vec3 mouth = this.fish.mouth();
        Vec3 goal = nearest(other, mouth);
        if (goal.distanceTo(mouth) < 0.1 + 0.15 * this.fish.lengthInBlocks())
        {
            if (other.hurt(this.fish.damageSources().mobAttack(this.fish), (float) (this.fish.biology().bite(this.fish.length()) * WildlifeConfig.biteStrength())))
                this.fish.envenom(other);
            this.fish.playSound(SoundEvents.PHANTOM_BITE, 0.6F, this.fish.getVoicePitch());
            leave(other, PAUSE);
        }
        else if (this.phaseTicks > longestStrike())
            leave(other, PAUSE);
        else
            this.fish.getMoveControl().setWantedPosition(goal.x, goal.y - this.fish.biology().mouthHeight() * this.fish.lengthInBlocks(), goal.z, this.fish.burst());
    }

    private double longestStrike()
    {
        return Math.max(LONGEST_STRIKE, TURN + 20.0 * STRIKE_RANGE / this.fish.biology().burstSpeed());
    }

    /** Whatever came of it, it now makes off. */
    private void leave(LivingEntity other, int pause)
    {
        this.phase = Phase.DONE;
        this.calmUntil = this.fish.tickCount + pause;
        this.warnedUntil = this.fish.tickCount + PAUSE;
        this.fish.frighten(other.position());
    }
}
