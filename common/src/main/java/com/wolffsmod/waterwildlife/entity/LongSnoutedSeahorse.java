package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Long-snouted seahorse, Langschnäuziges Seepferdchen, hippocampe moucheté. Holds on to seagrass with its tail. */
public class LongSnoutedSeahorse extends WildFish
{
    public LongSnoutedSeahorse(EntityType<? extends LongSnoutedSeahorse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONG_SNOUTED_SEAHORSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.long_snouted_seahorse.";
    }
}
