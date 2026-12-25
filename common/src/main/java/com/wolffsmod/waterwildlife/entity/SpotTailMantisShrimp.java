package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spot-tail mantis shrimp, Gemeiner Heuschreckenkrebs, squille ocellée. Spears its prey from a burrow in the mud. */
public class SpotTailMantisShrimp extends WildFish
{
    public SpotTailMantisShrimp(EntityType<? extends SpotTailMantisShrimp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOT_TAIL_MANTIS_SHRIMP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spot_tail_mantis_shrimp.";
    }
}
