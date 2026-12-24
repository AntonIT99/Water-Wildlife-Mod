package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Longfin bannerfish, Gewöhnlicher Wimpelfisch, poisson-cocher. Black and white with a long white pennant, in pairs above the reef. */
public class LongfinBannerfish extends WildFish
{
    public LongfinBannerfish(EntityType<? extends LongfinBannerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONGFIN_BANNERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.longfin_bannerfish.";
    }
}
