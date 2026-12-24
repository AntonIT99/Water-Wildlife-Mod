package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chum salmon, Ketalachs, saumon kéta. Silver at sea, barred with purple on its way to spawn. */
public class ChumSalmon extends WildFish
{
    public ChumSalmon(EntityType<? extends ChumSalmon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHUM_SALMON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chum_salmon.";
    }
}
