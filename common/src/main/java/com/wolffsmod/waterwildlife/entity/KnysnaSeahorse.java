package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Knysna Seahorse, Knysna-Seepferdchen, Hippocampe de Knysna. */
public class KnysnaSeahorse extends WildFish
{
    public KnysnaSeahorse(EntityType<? extends KnysnaSeahorse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KNYSNA_SEAHORSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.knysna_seahorse.";
    }
}
