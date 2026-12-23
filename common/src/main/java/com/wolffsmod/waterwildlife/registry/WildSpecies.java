package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.biology.FieldNotes;
import com.wolffsmod.waterwildlife.biology.FishBiology;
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
            && this.biology.hunting().suits(this.biology.typicalLength(), prey.biology.typicalLength());
    }
}
