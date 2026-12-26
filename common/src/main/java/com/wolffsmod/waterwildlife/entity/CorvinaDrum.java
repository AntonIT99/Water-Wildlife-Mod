package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Corvina Drum, Chilenischer Umberfisch, Courbine du Chili. */
public class CorvinaDrum extends WildFish
{
    public CorvinaDrum(EntityType<? extends CorvinaDrum> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CORVINA_DRUM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.corvina_drum.";
    }
}
