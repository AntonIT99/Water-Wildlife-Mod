package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cobia, Offiziersfisch, cobia. Long dark hunter that looks like a shark or a remora. */
public class Cobia extends WildFish
{
    public Cobia(EntityType<? extends Cobia> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COBIA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cobia.";
    }
}
