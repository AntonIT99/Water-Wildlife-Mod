package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Hunting;
import com.wolffsmod.waterwildlife.biology.Stun;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.entity.WildWalker;
import com.wolffsmod.waterwildlife.guide.FieldGuide;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.Comparator;
import java.util.EnumSet;

/**
 * Hunts as a pike does: creeps up on a fish, strikes from about its own length away, holds the catch
 * crosswise, turns it round and swallows it head first. A prey that notices the strike in time darts
 * aside, and the hunter shoots past.
 */
public class HuntGoal extends Goal
{
    private static final int LOOK_INTERVAL = 20;
    /** The nearest may be behind a rock, but whether a fish is in sight costs time to find out. */
    private static final int MOST_LOOKED_AT = 5;
    private static final double SIGHT = 10.0;
    /** One that lies on the bottom lets its prey come and does not go after it. */
    private static final double SIGHT_OF_RESTING = 2.5;
    /** A whale of six metres needs that much way to aim. */
    private static final double SIGHT_OF_HUGE = 16.0;
    /** At this multiple of its sight a prey is lost. */
    private static final double LOST = 1.4;
    private static final int LONGEST_STALK = 600;
    /** Farther from its leader, one of a shoal lets the prey go, well before {@link ShoalGoal} would lose the shoal. */
    private static final double FARTHEST_FROM_SHOAL = 11.0;
    /** The same of very long animals, in body lengths. */
    private static final double FARTHEST_FROM_POD = 3.0;
    /** It swims up at this multiple of its cruising speed, and creeps once it is this many strikes away. */
    private static final double APPROACH = 2.5;
    private static final double CREEPING_DISTANCE = 2.5;
    private static final int LONGEST_STRIKE = 16;
    /** Tonnes take longer to get there, and what they have stunned waits. */
    private static final int LONGEST_STRIKE_OF_HUGE = 60;
    private static final int LONGEST_MISS = 5;
    private static final int HOLD = 50;
    private static final int TURN = 15;
    private static final int SWALLOW = 25;
    private static final int PAUSE_AFTER_MISS = 600;
    private static final int PAUSE_AFTER_LOSS = 100;
    private static final double AIM = Math.cos(25.0 * Mth.DEG_TO_RAD);

    private enum Phase
    {
        STALK, STRIKE, HOLD, DONE
    }

    private final WildFish fish;
    private final Hunting hunting;
    private final double sight;
    private int untilLook;
    @Nullable
    private WildAnimal prey;
    private Phase phase = Phase.DONE;
    private int phaseTicks;
    /** Where a strike goes that the prey has noticed, or null if it follows the prey. */
    @Nullable
    private Vec3 missed;

    public HuntGoal(WildFish fish, Hunting hunting)
    {
        this.fish = fish;
        this.hunting = hunting;
        this.sight = fish.biology().swimStyle() == SwimStyle.RESTING ? SIGHT_OF_RESTING : fish.biology().isHuge() ? SIGHT_OF_HUGE : SIGHT;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilLook-- > 0 || !this.fish.isHungry() || !this.fish.isInWater())
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        this.prey = this.fish.level().getEntitiesOfClass(WildAnimal.class, this.fish.getBoundingBox().inflate(this.sight), this::isPrey).stream()
            .sorted(Comparator.comparingDouble(this.fish::distanceToSqr)).limit(MOST_LOOKED_AT).filter(this::isWithinReach).findFirst().orElse(null);
        return this.prey != null;
    }

    private boolean isWithinReach(WildAnimal other)
    {
        return this.fish.hasLineOfSight(other) && (!this.fish.biology().isHuge() || OpenWater.isClearWay(this.fish, middle(other)));
    }

    private boolean isPrey(WildAnimal other)
    {
        // Kept fish are the player's own, and a hunter in the next pond must not take them unless the player wants it so.
        return other != this.fish && other.isAlive() && (other.isWild() || WildlifeConfig.huntersEatKeptFish()) && other.isInWater() && !other.isCaught() && !other.isHidden() && !other.isHoldingOn()
            && this.fish.species().eats(this.fish.length(), other.species(), other.length());
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.phase != Phase.DONE && this.prey != null && this.prey.isAlive() && this.fish.isInWater();
    }

    /** A strike is over within half a second. */
    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        enter(Phase.STALK);
    }

    @Override
    public void stop()
    {
        if (this.prey != null && this.phase == Phase.HOLD)
            this.prey.release();
        this.prey = null;
        this.fish.setMouthOpen(false);
        this.phase = Phase.DONE;
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        WildAnimal target = this.prey;
        if (target == null)
            return;
        this.phaseTicks++;
        switch (this.phase)
        {
            case STALK -> stalk(target);
            case STRIKE -> strike(target);
            case HOLD -> hold(target);
            case DONE -> {
            }
        }
    }

    private void enter(Phase next)
    {
        this.phase = next;
        this.phaseTicks = 0;
    }

    private void giveUp(int pause)
    {
        this.untilLook = reducedTickDelay(pause);
        enter(Phase.DONE);
    }

    // ---- the hunt

    private void stalk(WildAnimal target)
    {
        if (this.phaseTicks > LONGEST_STALK || isLeftBehind() || target.distanceToSqr(this.fish) > Mth.square(LOST * this.sight) || !target.isInWater() || target.isCaught() || target.isHidden())
        {
            giveUp(PAUSE_AFTER_LOSS);
            return;
        }
        Vec3 way = withinReach(target).subtract(this.fish.mouth());
        if (way.length() <= this.hunting.strikeDistance() * this.fish.lengthInBlocks() && way.normalize().dot(this.fish.heading()) > AIM && this.fish.hasLineOfSight(target))
        {
            this.missed = null;
            stun(target);
            // What creeps neither sees it coming nor gets away. It is picked up, for a dash would only carry the hunter past it.
            boolean creeps = target.biology().body().creeps();
            if (!creeps && this.fish.getRandom().nextDouble() >= this.hunting.strikeSuccess())
            {
                this.missed = target.position();
                double side = this.fish.getRandom().nextBoolean() ? 1.0 : -1.0;
                target.dash(way.normalize().add(-way.z * side / way.length(), 0.3, way.x * side / way.length()));
                alarm(target);
            }
            if (!creeps)
                this.fish.dash(way);
            this.fish.setMouthOpen(true);
            this.fish.countStrike();
            enter(Phase.STRIKE);
            return;
        }
        swimAt(target, way.length() > CREEPING_DISTANCE * this.hunting.strikeDistance() * this.fish.lengthInBlocks() ? APPROACH : 1.0);
    }

    private boolean isLeftBehind()
    {
        WildFish leader = this.fish.leader();
        double farthest = this.fish.biology().isHuge() ? FARTHEST_FROM_POD * this.fish.lengthInBlocks() : FARTHEST_FROM_SHOAL;
        return leader != null && leader.distanceToSqr(this.fish) > Mth.square(farthest);
    }

    /** With a shock or a slap of the tail, if it is one that does so. Those next to its prey are hit too. */
    private void stun(WildAnimal target)
    {
        Stun stun = this.fish.biology().stun();
        if (stun == null)
            return;
        double reach = stun.reach() * this.fish.lengthInBlocks();
        for (WildAnimal other : this.fish.level().getEntitiesOfClass(WildAnimal.class, target.getBoundingBox().inflate(reach), this::isPrey))
        {
            if (other == target || other.distanceTo(target) < reach)
                other.stun(stun.seconds());
        }
        this.fish.showStun(middle(target));
    }

    private void strike(WildAnimal target)
    {
        if (this.missed != null)
        {
            if (this.phaseTicks > LONGEST_MISS)
                giveUp(PAUSE_AFTER_MISS);
            else
                this.fish.getMoveControl().setWantedPosition(this.missed.x, this.missed.y, this.missed.z, this.fish.burst());
            return;
        }
        double reach = 0.1 * this.fish.lengthInBlocks() + 0.35 * target.lengthInBlocks();
        // Another hunter may have been faster, or the prey is in its burrow by now.
        if (!target.isCaught() && !target.isHidden() && this.fish.mouth().distanceTo(withinReach(target)) < reach)
        {
            alarm(target);
            target.hold();
            this.fish.countCatch();
            FieldGuide.struck(this.fish);
            bubbles();
            enter(Phase.HOLD);
            return;
        }
        if (this.phaseTicks > (this.fish.biology().isHuge() ? LONGEST_STRIKE_OF_HUGE : LONGEST_STRIKE))
        {
            alarm(target);
            giveUp(PAUSE_AFTER_MISS);
            return;
        }
        swimAt(target, target.biology().body().creeps() ? APPROACH : this.fish.burst());
    }

    /** Everything that has to fear this hunter takes fright, whatever its species. */
    private void alarm(WildAnimal target)
    {
        for (WildAnimal witness : this.fish.level().getEntitiesOfClass(WildAnimal.class, target.getBoundingBox().inflate(WildAnimal.STARTLE_RADIUS), this::isPrey))
            witness.frighten(this.fish.position());
    }

    /** With the mouth, not with the middle of the body. */
    private void swimAt(WildAnimal target, double speed)
    {
        this.fish.getMoveControl().setWantedPosition(target.getX(), middle(target).y - this.fish.biology().mouthHeight() * this.fish.lengthInBlocks(), target.getZ(), speed);
    }

    private void hold(WildAnimal target)
    {
        target.hold();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
        float turned = Mth.clamp((this.phaseTicks - HOLD) / (float) TURN, 0.0F, 1.0F);
        double swallowed = Mth.clamp((this.phaseTicks - HOLD - TURN) / (double) SWALLOW, 0.0, 1.0);
        // Crosswise first, then with its head towards the throat, then in.
        target.setYRot(this.fish.getYRot() + 90.0F + 90.0F * turned);
        target.yBodyRot = target.getYRot();
        target.yHeadRot = target.getYRot();
        target.setXRot(0.0F);
        double ahead = 0.5 * target.lengthInBlocks() * turned - target.lengthInBlocks() * swallowed;
        Vec3 place = this.fish.mouth().add(this.fish.heading().scale(ahead));
        target.setPos(place.x, place.y - 0.5 * target.getBbHeight(), place.z);
        if (swallowed >= 1.0)
        {
            this.fish.eat(target, this.hunting);
            this.fish.playSound(SoundEvents.GENERIC_EAT, 0.3F, 0.8F);
            target.discard();
            enter(Phase.DONE);
        }
    }

    private void bubbles()
    {
        Vec3 mouth = this.fish.mouth();
        if (this.fish.level() instanceof ServerLevel level)
            level.sendParticles(ParticleTypes.BUBBLE, mouth.x, mouth.y, mouth.z, 3, 0.1, 0.1, 0.1, 0.02);
    }

    /**
     * Where the mouth has to be to take it. A fish on the bottom has its mouth above what sits there: a high one such as a triggerfish would never get down to an
     * urchin, so it bends down for the last bit.
     */
    private Vec3 withinReach(WildAnimal target)
    {
        Vec3 middle = middle(target);
        if (!(target instanceof WildWalker) && target.biology().swimStyle() != SwimStyle.RESTING)
            return middle;
        double bend = Mth.clamp(this.fish.mouth().y - middle.y, 0.0, this.fish.biology().mouthHeight() * this.fish.lengthInBlocks());
        return middle.add(0.0, bend, 0.0);
    }

    private static Vec3 middle(WildAnimal fish)
    {
        return fish.position().add(0.0, 0.5 * fish.getBbHeight(), 0.0);
    }
}
