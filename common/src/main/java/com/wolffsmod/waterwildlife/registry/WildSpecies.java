package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.FieldNotes;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Food;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Inhabitant;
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

    /** Whether one of this length, in cm, takes one of the other species and that length as food. */
    public boolean eats(double length, WildSpecies prey, double preyLength)
    {
        BodyPlan body = prey.biology.body();
        // Not every hunter can crack a shell or cares for newts, starfish taste of poison, and turtles are too slow for anything else.
        boolean isFood = body.isCrustacean()
            ? this.notes.food().contains(Food.CRUSTACEANS)
            : body == BodyPlan.NEWT ? this.notes.food().contains(Food.FROGS) : body != BodyPlan.STARFISH && this.biology.body() != BodyPlan.TURTLE;
        // Sharks leave their sharksuckers alone.
        boolean isSpared = prey.biology.isJellyfish() || prey.biology.cleans() || prey.biology.cling() != null && !prey.biology.cling().feeds();
        return this.biology.hunting() != null && isFood && !isSpared && this.biology.hunting().suits(length, prey.biology.lengthAsPrey(preyLength));
    }
}
