package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.FieldNotes;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Food;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Inhabitant;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.entity.WildAnimal;

import net.minecraft.world.entity.EntityType;

import java.util.Collections;
import java.util.function.Supplier;

/** A species that settles in waters by itself. */
public record WildSpecies(String id, Supplier<? extends EntityType<? extends WildAnimal>> type, FishBiology biology, Habitat habitat, FieldNotes notes) implements Inhabitant
{
    @Override
    public double kilograms()
    {
        return this.biology.massKilograms(this.biology.typicalLength());
    }

    @Override
    public boolean hunts(Inhabitant other)
    {
        return this.biology.hunting() != null && other instanceof WildSpecies prey && !Collections.disjoint(this.habitat.abundance().keySet(), prey.habitat.abundance().keySet())
            && eats(this.biology.typicalLength(), prey, prey.biology.typicalLength());
    }

    /** Whether a rod or a bucket can catch one. Of those that no rod catches, some are small enough for a bucket, at least when young. */
    public boolean isCatchable()
    {
        double shortest = this.biology.young() == null ? this.biology.minLength() : Math.min(this.biology.minLength(), this.biology.young().shortest());
        return !this.biology.isSpared() || shortest <= WildAnimal.BUCKET_LENGTH;
    }

    /** Whether it is a crab of the shore, at home in the shallowest water, which leaves it by night. Those that need deeper water never do. */
    public boolean goesAshore()
    {
        return this.biology.body() == BodyPlan.CRAB && this.habitat.abundance().containsKey(WaterKind.COAST) && this.habitat.minWaterDepth() < 2;
    }

    /** Whether it goes after what swims. A wolffish or a turtle does not, whose hunt is for what sits on the bottom. */
    public boolean huntsFish()
    {
        return this.biology.hunting() != null && this.biology.body() != BodyPlan.TURTLE
            && (this.notes.food().isEmpty() || this.notes.food().contains(Food.FISH) || this.notes.food().contains(Food.CEPHALOPODS));
    }

    /** Whether it lives on starfish that it does not swallow but feeds on. Those that hunt have their {@link com.wolffsmod.waterwildlife.biology.Hunting}. */
    public boolean feedsOnStarfish()
    {
        return this.biology.hunting() == null && this.notes.food().contains(Food.STARFISH);
    }

    /** Whether it feeds on this one: a starfish of its own waters. It would not know those of other seas, with which a player may keep it. */
    public boolean feedsOnStarfish(WildSpecies other)
    {
        return feedsOnStarfish() && other.biology.body() == BodyPlan.STARFISH && !Collections.disjoint(this.habitat.realms(), other.habitat.realms());
    }

    /** Whether one of this length, in cm, takes one of the other species and that length as food. */
    public boolean eats(double length, WildSpecies prey, double preyLength)
    {
        BodyPlan body = prey.biology.body();
        Food foodClass = body.foodClass();
        // Not every hunter can crack a shell or cares for newts or jelly, and those that live on shells are too slow for anything else.
        boolean isFood = !body.isDistasteful() && (foodClass == null ? huntsFish() : this.notes.food().contains(foodClass));
        // Who lives on squid, as a sperm whale does, leaves fish alone while it looks for them.
        if (isFood && this.notes.food().indexOf(Food.CEPHALOPODS) == 0)
            isFood = body.isCephalopod();
        // Sharks leave their sharksuckers alone.
        boolean isSpared = prey.biology.cleans() || prey.biology.poisonous() || prey.biology.cling() != null && !prey.biology.cling().feeds();
        // As are pilot fish by those they escort, but by no other hunter.
        isSpared |= prey.biology.escort() != null && prey.biology.escort().suits(preyLength, this.biology, length);
        return this.biology.hunting() != null && isFood && !isSpared && this.biology.hunting().suits(length, prey.biology.lengthAsPrey(preyLength));
    }
}
