package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bullethead parrotfish, Kugelkopf-Papageifisch, perroquet brûlé. The large ones are males in green and blue. */
public class BulletheadParrotfish extends WildFish
{
    public BulletheadParrotfish(EntityType<? extends BulletheadParrotfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BULLETHEAD_PARROTFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bullethead_parrotfish.";
    }
}
