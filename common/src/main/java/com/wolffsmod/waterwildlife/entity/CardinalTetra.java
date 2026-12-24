package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cardinal tetra, Roter Neon, tétra cardinal. Like the neon tetra, but red along its whole length. */
public class CardinalTetra extends WildFish
{
    public CardinalTetra(EntityType<? extends CardinalTetra> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CARDINAL_TETRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cardinal_tetra.";
    }
}
