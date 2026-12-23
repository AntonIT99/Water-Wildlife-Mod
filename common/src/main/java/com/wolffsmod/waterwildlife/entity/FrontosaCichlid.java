package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Frontosa cichlid, Tanganjika-Beulenkopf, frontosa. A calm, banded giant among the cichlids of Lake Tanganyika. */
public class FrontosaCichlid extends WildFish
{
    public FrontosaCichlid(EntityType<? extends FrontosaCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRONTOSA_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.frontosa_cichlid.";
    }
}
