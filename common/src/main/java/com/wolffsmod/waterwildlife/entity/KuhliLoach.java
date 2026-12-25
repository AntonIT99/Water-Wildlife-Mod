package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Kuhli loach, Dornauge, loche kuhli. Threads itself through leaf litter at night. */
public class KuhliLoach extends WildFish
{
    public KuhliLoach(EntityType<? extends KuhliLoach> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KUHLI_LOACH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.kuhli_loach.";
    }
}
