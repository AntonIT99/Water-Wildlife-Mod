package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Puffadder Shyshark, Puffotter-Katzenhai, Roussette vipérine. */
public class PuffadderShyshark extends WildFish
{
    public PuffadderShyshark(EntityType<? extends PuffadderShyshark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PUFFADDER_SHYSHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.puffadder_shyshark.";
    }
}
