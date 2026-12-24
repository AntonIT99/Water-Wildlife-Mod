package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chinese giant salamander, Chinesischer Riesensalamander, salamandre géante de Chine. The largest amphibian; hides among stones by day. */
public class ChineseGiantSalamander extends WildFish
{
    public ChineseGiantSalamander(EntityType<? extends ChineseGiantSalamander> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHINESE_GIANT_SALAMANDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chinese_giant_salamander.";
    }
}
