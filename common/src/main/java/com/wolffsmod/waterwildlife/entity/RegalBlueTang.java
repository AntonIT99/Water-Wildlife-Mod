package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Regal blue tang, Paletten-Doktorfisch, chirurgien bleu. Loose groups just above the reef. */
public class RegalBlueTang extends WildFish
{
    public RegalBlueTang(EntityType<? extends RegalBlueTang> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.REGAL_BLUE_TANG;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.regal_blue_tang.";
    }
}
