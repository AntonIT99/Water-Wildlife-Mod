package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sand steenbras, Marmorbrasse, marbré. Searches the sand of beaches in shoals, a long snout ahead. */
public class SandSteenbras extends WildFish
{
    public SandSteenbras(EntityType<? extends SandSteenbras> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SAND_STEENBRAS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sand_steenbras.";
    }
}
